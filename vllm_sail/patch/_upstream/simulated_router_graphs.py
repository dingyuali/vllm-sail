# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: F821
from __future__ import annotations

import torch

# Capture bodies from vLLM 4ba787ec9959e566d3b587a796dff07673324da5; bind_body supplies upstream globals.


def __call__(self, *args: Any, **kwargs: Any) -> Any | None:
    if not is_forward_context_available():
        # No forward context means we are outside the normal
        # inference path (e.g. a vision encoder forward pass).
        # Just run the underlying function without cudagraphs.
        return self.runnable(*args, **kwargs)

    forward_context = get_forward_context()
    batch_descriptor = forward_context.batch_descriptor
    cudagraph_runtime_mode = forward_context.cudagraph_runtime_mode

    if (
        cudagraph_runtime_mode == CUDAGraphMode.NONE
        or cudagraph_runtime_mode != self.runtime_mode
    ):
        # CUDAGraphMode.NONE could mean the profile run, a warmup run, or
        # running without cudagraphs.
        # We do not trigger capture/replay if the runtime mode is not
        # matches. This enables properly dispatching to the correct
        # CUDAGraphWrapper when nesting multiple instances with different
        # runtime modes.
        return self.runnable(*args, **kwargs)

    assert batch_descriptor is not None
    if batch_descriptor not in self.concrete_cudagraph_entries:
        # create a new entry for this batch descriptor
        self.concrete_cudagraph_entries[batch_descriptor] = CUDAGraphEntry(
            batch_descriptor=batch_descriptor
        )

    entry = self.concrete_cudagraph_entries[batch_descriptor]

    if entry.cudagraph is None:
        if self.cudagraph_options.debug_log_enable:
            # Since we capture cudagraph for many different shapes and
            # capturing is fast, we don't need to log it for every
            # shape. E.g. we only log it for the first subgraph in
            # piecewise mode.
            logger.debug(
                "Capturing a cudagraph on (%s,%s)",
                self.runtime_mode.name,
                entry.batch_descriptor,
            )
        # validate that cudagraph capturing is legal at this point.
        validate_cudagraph_capturing_enabled()

        input_addresses = [
            x.data_ptr() for x in args if isinstance(x, torch.Tensor)
        ]
        entry.input_addresses = input_addresses
        cudagraph = torch.cuda.CUDAGraph()
        # PPU MODIFICATION: begin
        from vllm_sail.registry.simulated_router import register_routing_generator

        register_routing_generator(cudagraph)
        # PPU MODIFICATION: end

        with ExitStack() as stack:
            if self.cudagraph_options.gc_disable:
                # during every model forward for piecewise cudagraph
                # mode, we will capture many pieces of cudagraphs
                # (roughly one per layer). running gc again and again
                # across layers will make the cudagraph capture very slow.
                # therefore, we only run gc for the first graph,
                # and disable gc for the rest of the graphs.
                stack.enter_context(
                    patch("gc.collect", lambda *args, **kwargs: None)
                )
                stack.enter_context(
                    patch(
                        "torch.accelerator.empty_cache",
                        lambda *args, **kwargs: None,
                    )
                )

            graph_pool = stack.enter_context(
                capture_pool(self.graph_pool, self.vllm_config)
            )

            # Sync offloader's copy stream before capture.
            # Ensure any pre-capture prefetches from offloader are complete.
            get_offloader().sync_prev_onload()

            # mind-exploding: carefully manage the reference and memory.
            with torch.cuda.graph(
                cudagraph,
                pool=graph_pool,
                stream=current_stream(),
            ):
                # `output` is managed by pytorch's cudagraph pool
                output = self.runnable(*args, **kwargs)
                # Join offloader's copy stream after forward to avoid
                # unjoined stream error. The last layer's start_prefetch
                # forks copy_stream, but wait_prefetch only happens in
                # the next forward pass.
                get_offloader().join_after_forward()
                if self.cudagraph_options.weak_ref_output:
                    # by converting it to weak ref,
                    # the original `output` will immediately be released
                    # to save memory. It is only safe to do this for
                    # the last graph in piecewise cuadgraph mode, because
                    # the output of the last graph will not be used by
                    # any other cuda graph.
                    output = weak_ref_tensors(output)

        # here we always use weak ref for the output
        # to save memory
        entry.output = weak_ref_tensors(output)
        entry.cudagraph = cudagraph

        compilation_counter.num_cudagraph_captured += 1

        # important: we need to return the output, rather than
        # the weak ref of the output, so that pytorch can correctly
        # manage the memory during cuda graph capture
        return output

    if self.is_debugging_mode:
        # check if the input addresses are the same
        new_input_addresses = [
            x.data_ptr() for x in args if isinstance(x, torch.Tensor)
        ]
        assert new_input_addresses == entry.input_addresses, (
            f"Input addresses for cudagraphs are different "
            f"during replay. Expected {entry.input_addresses}, "
            f"got {new_input_addresses}"
        )

    # Sync offloader before replay - ensures any external dependencies
    # from pre-capture prefetches are satisfied.
    get_offloader().sync_prev_onload()
    entry.cudagraph.replay()
    return entry.output


def _begin_segment(self) -> None:
    assert not self._capturing
    g = torch.cuda.CUDAGraph()
    # PPU MODIFICATION: begin
    from vllm_sail.registry.simulated_router import register_routing_generator

    register_routing_generator(g)
    # PPU MODIFICATION: end
    if self.pool is not None:
        g.capture_begin(pool=self.pool)
    else:
        g.capture_begin()
    self._current_graph = g
    self._capturing = True


@torch.inference_mode()
def capture(
    self,
    create_forward_fn: CreateForwardFn,
    progress_bar_desc: str = "Capturing CUDA graphs",
) -> None:
    """Capture CUDA graphs.

    Args:
        create_forward_fn: Factory that prepares inputs (OUTSIDE graph) and
            returns a forward_fn. For FULL and breakable PIECEWISE modes,
            it is invoked once with warmup=True and again with warmup=False
            because attention backends may mutate or lazily initialize
            metadata during warmup.
        progress_bar_desc: Description shown on the capture progress bar.

    """
    with graph_capture(device=self.device), ExitStack() as stack:
        if self.ubatch_runner is not None:
            # Join parked threads on failure to avoid blocking later captures.
            stack.callback(self.ubatch_runner.abort_pending_run)
        # Capture in order: PIECEWISE first, then FULL. PIECEWISE has larger
        # activations so FULL activations should fit in already allocated
        # buffers in the graph pool.
        for mode in [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL]:
            if mode not in self._capture_descs:
                continue

            descs = self._capture_descs[mode]
            if (
                mode == CUDAGraphMode.FULL
                and self._max_full_descs_to_capture is not None
            ):
                # Profiling only: capture a sample of the largest FULL
                # graphs; the total cost is extrapolated from their
                # per-graph memory deltas.
                descs = descs[: self._max_full_descs_to_capture]
            if is_global_first_rank():
                descs = tqdm(descs, desc=f"{progress_bar_desc} ({mode.name})")
            for desc in descs:
                # Prepare inputs and get forward function
                forward_fn = create_forward_fn(desc, warmup=True)

                # Warmup
                forward_fn(CUDAGraphMode.NONE)

                # Capture
                logger.debug(
                    "CG Capture: mode=%s, batch_desc=%s",
                    desc.cg_mode.name,
                    desc,
                )
                if (
                    desc.cg_mode == CUDAGraphMode.PIECEWISE
                    and not self.use_breakable_cg
                ):
                    forward_fn(CUDAGraphMode.PIECEWISE)
                else:
                    # Capture with fresh attention state.
                    forward_fn = create_forward_fn(desc, warmup=False)
                    if desc.cg_mode == CUDAGraphMode.PIECEWISE:
                        forward_fn(CUDAGraphMode.PIECEWISE)
                        continue
                    assert desc not in self.graphs, (
                        f"Graph already captured for {desc}"
                    )
                    graph = torch.cuda.CUDAGraph()
                    # PPU MODIFICATION: begin
                    from vllm_sail.registry.simulated_router import (
                        register_routing_generator,
                    )

                    register_routing_generator(graph)
                    # PPU MODIFICATION: end
                    # Sync offloader's copy stream before capture.
                    # Ensure any pre-capture prefetches from offloader are complete.
                    get_offloader().sync_prev_onload()
                    if self._capture_mem_samples is not None:
                        torch.accelerator.synchronize()
                        free_before = torch.accelerator.get_memory_info()[0]
                    with (
                        capture_pool(self.pool, self.vllm_config) as pool,
                        torch.cuda.graph(
                            graph, pool, stream=self._capture_stream(desc)
                        ),
                    ):
                        forward_fn(CUDAGraphMode.NONE)
                        # Join offloader's copy stream after forward to avoid
                        # unjoined stream error. The last layer's start_prefetch
                        # forks copy_stream, but wait_prefetch only happens in
                        # the next forward pass.
                        get_offloader().join_after_forward()
                    if self._capture_mem_samples is not None:
                        torch.accelerator.synchronize()
                        free_after = torch.accelerator.get_memory_info()[0]
                        self._capture_mem_samples.append(free_before - free_after)
                    self.graphs[desc] = graph
                    compilation_counter.num_cudagraph_captured += 1

    self._graphs_captured = True
