---
name: ds4-code
description: Work effectively in the DwarfStar/DS4 native inference repository. Use for code changes, reviews, debugging, architecture, builds, tests, or performance work involving DeepSeek V4 Flash/PRO or GLM 5.2; C engine/session and GGUF loading; Metal, CUDA, or ROCm backends; SSD streaming; pipeline or tensor parallelism; multi-GPU placement and batching; CLI, server, coding agent, DSML tools, disk KV cache, speculative decoding, GGUF/imatrix tooling, quality fixtures, and benchmarks.
---

# DS4 Code

## Establish Context

Start every non-trivial task from repository evidence:

1. Run `git status --short`. Preserve unrelated user changes.
2. Read `AGENT.md` for project constraints.
3. Read `CONTRIBUTING.md` before choosing correctness or speed checks.
4. Read `Makefile` for current build and test targets; do not infer targets from platform conventions.
5. Read the smallest owning headers and implementations, then use `rg` for exact symbols, flags, formats, and tests.
6. Read `README.md` before changing supported models, model files, defaults, flags, API behavior, topology, or user-facing examples.
7. Read `QA_BEFORE_RELEASES.md` for releases and for broad or high-risk parser, loader, cache, speculative, backend, or distributed changes that need its focused gates or remote hardware matrix.

Treat repository files as authoritative when this skill and the code disagree.

## Preserve Project Shape

DwarfStar is a small, self-contained native inference engine specialized for supported DeepSeek V4 Flash/PRO and GLM 5.2 GGUF layouts. Do not turn it into a generic GGUF runner.

- Preserve C as the core language, Objective-C only for Metal runtime glue, and CUDA/HIP only for GPU backends. Do not introduce C++ application code.
- Keep `ds4.h` as the narrow public engine/session/token boundary. Keep tensor details out of CLI, server, agent, and persistence policy.
- Keep normal Metal model loading mmap-backed. Keep SSD-streaming buffers, reads, cache ownership, and overlap explicit.
- Treat Metal, CUDA, ROCm, SSD streaming, distributed inference, and CPU reference behavior as related paths whenever shared engine code changes.
- Treat CPU as reference/debug code. Do not optimize it as a production backend or run huge CPU inference on macOS.
- Preserve correctness before speed. Reject unexplained token, logit, attention, MoE routing, KV, tokenizer, template, tool-call, or cache drift.
- Avoid permanent semantic variants behind flags. Use diagnostic switches only to prove the single intended release path.
- Keep comments compact and local. Explain non-obvious shapes, ordering, cache lifetimes, memory policy, synchronization, and protocol invariants.
- Avoid modifying vendored `rax.*`, `linenoise.*`, or `cuda/mmq/` provenance files unless the task owns them.

## Map Ownership

### Engine And State

- `ds4.h`: public engine/session/token API, engine options, and model-independent frontend contract.
- `ds4.c`: supported GGUF parsing, model graphs, tokenizer/chat rendering, sampling, sessions, KV state, CPU reference path, batching, speculative hooks, graph payloads, and model-family dispatch.
- `ds4_ssd.h`, `ds4_ssd.c`: shared SSD-streaming option parsing, cache sizing, and memory locking helpers. Keep backend expert caches in backend implementations.
- `ds4_layer_pack.h`, `ds4_layer_pack.c`: deterministic layer placement under per-device budgets.

### GPU Backends

- `ds4_gpu.h`: backend-neutral tensor, graph, kernel, streaming-cache, batching, and optional fused-operation contract.
- `ds4_gpu_mgpu.h`: multi-GPU device contexts, tensor placement, cross-device copies, model-map registration, and lookup-cache contract.
- `ds4_gpu_args.h`, `ds4_gpu_args.c`: shared `--gpu-vram` and `--gpu-devices` parsing used by CLI, server, agent, and benchmark.
- `ds4_metal.m`, `metal/*.metal`: Metal runtime, residency, command scheduling, wrapper calls, kernels, SSD-streaming cache, and Metal batching.
- `ds4_cuda.cu`, `cuda/mmq/`, `ds4_iq2_tables_cuda.inc`: CUDA runtime, multi-GPU execution, CUDA tensor/expert parallelism, quantized kernels, and MMQ support.
- `ds4_rocm.cu`, `ds4_rocm.h`, `ds4_rocm_compat.cu`, `rocm/*.cuh`: ROCm/Strix Halo backend and backend-specific kernels. Use `ds4_rocm_unavailable.cu` for unsupported optional hooks.

### Topology

- `ds4_distributed.h`, `ds4_distributed.c`: pipeline-distributed coordinator/worker protocol, layer slices, activation transport, remote KV synchronization, and topology-neutral session payloads.
- `ds4_tp.h`, `ds4_tp.c`: two-machine Metal tensor parallel control protocol and TCP/RDMA gate exchange.
- CUDA multi-GPU placement spans `ds4.c`, `ds4_gpu_mgpu.h`, `ds4_gpu_args.*`, `ds4_layer_pack.*`, and `ds4_cuda.cu`; `--cuda-tensor-parallel` adds the DeepSeek Flash TP/EP path.

### Programs And Persistence

- `ds4_cli.c`: `./ds4`, one-shot generation, REPL, transcript reuse, diagnostics, and distributed roles.
- `ds4_server.c`: `./ds4-server`, OpenAI Chat/Responses and Anthropic APIs, JSON/SSE, worker scheduling, resident session batching, DSML/tool canonicalization, exact replay, and disk-cache policy.
- `ds4_agent.c`: native coding agent, DSML parsing/execution, terminal state, slash commands, and session lifecycle.
- `ds4_web.h`, `ds4_web.c`: Chrome DevTools Protocol browser/search helper for the native agent.
- `ds4_kvstore.h`, `ds4_kvstore.c`: disk checkpoint index, byte-prefix lookup, header/trailer format, eviction, and extension hooks. Let the engine own graph payload serialization and server/agent own outer persistence policy.
- `ds4_help.h`, `ds4_help.c`: shared option help and rendering.
- `ds4_bench.c`, `speed-bench/`: throughput measurement, reference CSVs, prompts, and plots.
- `ds4_eval.c`: capability evaluation and extractor self-tests.

### Tools And Tests

- `tests/ds4_test.c`: main grouped regression runner. Run `./ds4_test --list` instead of assuming its switches.
- `tests/ds4_agent_test.c`: native-agent parser, edit, cache, and terminal behavior.
- `tests/test_*`: focused backend, quant, placement, batching, and correctness tests.
- `tests/test-vectors/`: checkpoint-specific official and local continuation fixtures. Never compare a model against a different checkpoint's fixture.
- `gguf-tools/`: supported GGUF conversion, quantization, imatrix, and quality scoring. Read the closest README before changing formats.
- `dir-steering/`: directional steering vector generation and examples.

## Route Changes

- For model loading, model-family dispatch, graph shapes, tokenizer, chat templates, sampling, or session state, start with `ds4.h` and targeted `ds4.c` symbols.
- For a backend operation declared in `ds4_gpu.h`, inspect every implementation or explicit unsupported stub. Keep argument order, shape meaning, synchronization, and fallback semantics aligned.
- For Metal kernels, check the wrapper in `ds4_metal.m` and the matching `metal/*.metal` entry point together.
- For CUDA or ROCm changes, inspect shared GPU contracts plus the relevant backend. Do not port backend-specific tuning blindly.
- For SSD streaming, verify resident and streaming paths, hot preload, cold misses, cache eviction, prefill/decode overlap, mmap/lock lifetime, and the affected model/quant layouts.
- For multi-GPU placement, keep option parsing, capacity accounting, layer packing, actual tensor ownership, cross-device synchronization, and refusal paths consistent.
- For pipeline distribution or Metal TP, preserve ordinary `ds4_session_*` frontend behavior, identity checks, prompt/KV lockstep, snapshot compatibility, disconnect handling, and supported-combination rejection.
- For server protocol work, inspect all three API surfaces and both streaming and non-streaming paths. Preserve exact sampled DSML bytes across tool replay and disk-cache restore.
- For KV or session rewrite work, verify live prefix reuse, rewind/rebuild boundaries, model/quant/context compatibility, payload bounds, trailer hooks, eviction, corrupted files, and distributed topology neutrality.
- For speculative decoding, keep the target model authoritative. Compare greedy output byte-for-byte with ordinary decode and cover partial acceptance, rejection, replay, cancellation, and KV/logit identity.
- For model or quantization support, reject unsupported tensor layouts early and run the fixture for the exact model family and checkpoint.

## Check The Compatibility Matrix

Before editing shared inference code, identify the relevant cross-product:

- Model: DeepSeek V4 Flash, DeepSeek V4 PRO, or GLM 5.2.
- Backend: Metal, CUDA, ROCm, or CPU reference.
- Memory: resident, SSD streaming, split GGUF, or multi-device placement.
- Topology: single device, CUDA multi-GPU, CUDA TP/EP, pipeline distributed, or two-Mac TCP/RDMA TP.
- Workload: prefill, serial decode, speculative verify, session batch, or mixed prefill/decode.
- Frontend: CLI, server, agent, eval, benchmark, or quality scorer.
- State: fresh, live-prefix reuse, rewind, disk restore, distributed restore, cancellation, or disconnect.

Test every affected supported cell. Add an early, tested refusal for unsupported combinations instead of allowing late graph or kernel failure.

## Validate Proportionally

Run narrow checks first, then broaden based on impact. Record commands, hardware/backend, exact GGUF/checkpoint/quant, context, and non-default flags. Treat warnings as failures.

### Fast Local Checks

- Always run `git diff --check`.
- Run the narrow focused test or compile target for the changed module.
- Run `make` on macOS for the normal Metal binaries.
- Run `make cpu` as a CPU portability compile check when shared C code changes; do not use it for large inference.
- Run `make test` for broad engine, frontend, parser, placement, or shared behavior changes when feasible.
- Run `./ds4_test --server` for JSON, HTTP, SSE, prompt rendering, thinking, tools, cache policy, or replay changes.
- Run `./ds4_agent_test` for native-agent parsing, editing, terminal, tool, or cache changes.
- Run `./ds4-eval --self-test-extractors` for evaluator changes.
- Run `tests/test_gpu_args_cli.sh` after shared executable option or GPU placement changes.

### Model-Backed Correctness

- Use `DS4_TEST_MODEL=/path/to/model.gguf` to select the exact supported model.
- Run `./ds4_test --logprob-vectors` and `--local-golden-vectors` after tokenizer, template, attention, KV, kernel, quantization, prompt, or logits changes.
- Run `./ds4_test --long-context` for attention, KV, prefill, compression, or long-context changes.
- Run `./ds4_test --tool-call-quality` and `--think-tool-recovery` for model-facing tool/reasoning behavior.
- Run `./ds4_test --metal-kernels` or a narrower focused kernel binary for Metal numerics.
- Use `DS4_TEST_SSD_STREAMING=1` plus the relevant streaming test for SSD paths.
- Run `make test-metal-session-batch` with the relevant model and session counts for Metal batching.
- Run `tests/glm_long_context_smoke.sh /path/to/model.gguf` for GLM graph, KV, or long-context work.
- Run `make dspark-acceptance`, `make dspark-verify-depth`, or `make mtp-verify-depth` for their respective speculative paths and matching support GGUFs.

### Backend And Release Checks

- Build CUDA with `make cuda-spark`, `make cuda-generic`, or `make cuda CUDA_ARCH=sm_N`; plain `make` on Linux only prints help.
- Run `make cuda-regression`, CUDA focused tests, and the session/mixed-batch targets on matching CUDA hardware.
- Build Strix Halo with `make strix-halo` (`make rocm` is an alias) and follow `STRIXHALO.md` for machine setup.
- Benchmark with `./ds4-bench` using identical model, backend, context sweep, power/thermal state, and load before and after. Compare prefill and generation throughput.
- Score GGUF or quantization changes with `gguf-tools/quality-testing/score_official` and `compare_scores.py`; lower `avg_nll` is better, but also inspect checkpoint-specific agreement metrics.
- Follow `QA_BEFORE_RELEASES.md` for releases, remote hardware, distributed/TCP/RDMA, full model-family/backend quality, security fixtures, and performance gates.

Do not claim an unrun backend passed. If a model, hardware, peer machine, or permission is unavailable, run all useful local checks and report the exact gap. Ask before using remote distributed or CUDA machines, and obey host-specific permission rules in `QA_BEFORE_RELEASES.md`.

## Debug Efficiently

- Use `./ds4 --dump-tokens` to isolate tokenization and special-token issues without inference.
- Use `./ds4 --dump-logprobs ... --temp 0` to separate sampling from logit/model drift.
- Use `./ds4 --dump-logits ...` for exact graph comparisons.
- Use `./ds4-server --trace FILE ...` for rendered prompts, cache decisions, generated text, and tool-parser events.
- Prefer short deterministic prompts and exact logits/tokens before long sampled chats.
- Reproduce performance issues with fixed model, context, prompt, power state, and backend; never trade unexplained correctness drift for throughput.

## Operate Safely

- Do not run multiple huge model processes concurrently; preserve the instance lock.
- Avoid large CPU inference runs on macOS because very large mappings have triggered kernel VM failures.
- Do not download models or dependencies unless explicitly requested or required with approval.
- Do not initiate remote, distributed, RDMA, CUDA, or release-fleet tests without the required user permission.

