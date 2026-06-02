---
name: ds4-code
description: Use when working in the DwarfStar/DS4 repository: navigating the C, Metal, CUDA, CLI, server, agent, KV-cache, GGUF tooling, tests, and performance workflows for DeepSeek V4 Flash/PRO native inference.
---

# DS4 Code

Use this skill for code changes, reviews, debugging, testing, or architecture questions in this repository.

## Repository Identity

DwarfStar/DS4 is a narrow, self-contained native inference engine for DeepSeek V4 Flash and PRO. It is not a generic GGUF runner. Preserve the project shape: small C codebase, Objective-C only for Metal runtime glue, CUDA only for the Linux GPU backend, and no C++.

Primary constraints:

- Correctness comes before speed. Do not keep a faster path with unexplained attention, KV-cache, tokenizer, logits, or tool-call drift.
- Keep public APIs narrow. CLI, server, and agent code should use `ds4.h` and must not learn tensor internals.
- Keep model loading mmap-backed. Do not eagerly copy full GGUF model data unless the existing backend cache path explicitly does it for a bounded range.
- Treat whole-model Metal graph inference as the production path on macOS.
- Treat CPU as reference/debug/diagnostic code. Avoid large CPU inference runs on macOS.
- Do not add permanent semantic variants behind flags. Diagnostic switches are acceptable when they validate the one release path.

## Code Map

- `ds4.c`: core engine; GGUF loading, tokenizer/chat rendering, sampling, CPU reference path, graph/session orchestration, KV payload serialization, MTP/speculative hooks, directional steering.
- `ds4.h`: public engine/session/token API. Keep this boundary narrow and stable.
- `ds4_gpu.h`: backend-neutral GPU tensor and kernel API used by `ds4.c`.
- `ds4_metal.m`: Objective-C Metal runtime, tensor implementation, command scheduling, kernel wrapper calls, mmap/model range handling.
- `metal/*.metal`: Metal kernels for dense ops, norms, RoPE, compressed KV, attention, MoE, quantized matmul, row/index helpers.
- `ds4_cuda.cu`: CUDA backend implementation matching `ds4_gpu.h`.
- `ds4_iq2_tables_cuda.inc`: CUDA-side IQ2 lookup tables.
- `ds4_cli.c`: `./ds4` command line tool, REPL, prompt construction, generation, logits/logprob/perplexity diagnostics.
- `ds4_server.c`: `./ds4-server`; OpenAI/Anthropic compatible HTTP API, streaming, worker queue, prompt rendering, tool-call mapping, thinking controls, disk KV policy.
- `ds4_agent.c`: native coding agent; integrated inference loop, DSML tool parsing/execution, slash commands, session save/switch/delete, browser tool integration.
- `ds4_web.c`, `ds4_web.h`: Chrome DevTools Protocol helper used by the native agent for search/page visits.
- `ds4_kvstore.c`, `ds4_kvstore.h`: disk KV checkpoint index, headers, eviction, prefix matching, payload/trailer hooks.
- `ds4_bench.c`: throughput benchmarks.
- `ds4_eval.c`: eval/self-test helpers.
- `tests/ds4_test.c`: C regression runner for server logic, vectors, long context, tool-call quality, and Metal kernels.
- `tests/test-vectors/`: official continuation vector manifests and prompts.
- `gguf-tools/`: offline GGUF conversion, quantization, imatrix, and quality scoring tools.
- `dir-steering/`: directional steering vector build/eval tools and examples.
- `speed-bench/`: benchmark prompts, CSVs, and plot script.
- `rax.*`, `linenoise.*`: vendored support code. Avoid modifying unless the request is specifically about these components.

## First Files To Read

For any non-trivial task, start with the smallest relevant set:

- Engine/session/tokenizer/model loading: read `ds4.h`, then targeted sections of `ds4.c`.
- GPU behavior: read `ds4_gpu.h`, then `ds4_metal.m` or `ds4_cuda.cu`, then the specific `metal/*.metal` kernel if on Metal.
- API/server behavior: read `ds4_server.c`, plus `ds4_kvstore.h` if cache behavior is involved.
- Native agent/tool behavior: read `ds4_agent.c`; read `ds4_web.h`/`ds4_web.c` only for browser/search tools.
- KV persistence: read `ds4_kvstore.h` and targeted functions in `ds4_kvstore.c`; remember the engine owns serialized graph payloads and server/agent own outer persistence policy.
- Build/test choices: read `Makefile` and `CONTRIBUTING.md`.
- User-facing docs or behavior flags: search `README.md` before changing names, defaults, CLI flags, API behavior, or examples.

Use `rg` for symbol and option searches. Prefer exact function/flag searches over broad file reads.

## Change Workflow

1. Identify the owning layer before editing. Changes to math, shapes, caches, or graph state usually belong in `ds4.c` plus one or more backend files. Changes to request parsing or wire format usually belong in `ds4_server.c`. Changes to persisted cache policy usually belong in `ds4_kvstore.c`.
2. Preserve cross-backend contracts. Any function declared in `ds4_gpu.h` must have compatible Metal and CUDA behavior unless it is explicitly backend-gated.
3. Keep CPU/reference paths coherent with production behavior when the shared logic depends on them, but do not optimize CPU for large macOS runs.
4. When changing tokenization, chat rendering, thinking modes, tool calls, logprobs, or server protocol behavior, expect `tests/ds4_test.c --server` and official vector checks to matter.
5. When changing KV state, session rewrite, prompt prefix matching, or disk cache files, verify both in-memory session behavior and `ds4_kvstore` persistence logic.
6. When changing Metal kernels or wrapper dimensions, check both wrapper argument order in `ds4_metal.m` and kernel indexing/shape assumptions in `metal/*.metal`.
7. When changing CUDA backend code, keep `ds4_cuda.cu` aligned with `ds4_gpu.h` and run CUDA tests on a CUDA machine when available.
8. Add compact comments near inference mechanics, cache lifetimes, memory policy, or API orchestration when the reason is not obvious locally.

## Validation Matrix

Choose validation based on blast radius:

- General macOS Metal build: `make`
- CPU build portability: `make cpu`
- Unit/regression suite: `make test`
- Server/API/prompt rendering quick check: `./ds4_test --server`
- Official logits/token regression: `./ds4_test --logprob-vectors`
- Long-context retrieval behavior: `./ds4_test --long-context`
- Tool-call model behavior: `./ds4_test --tool-call-quality`
- Metal kernel numeric checks: `./ds4_test --metal-kernels`
- CUDA smoke/regression on CUDA machines: `make cuda-regression`
- Speed regressions: run `./ds4-bench` with the same model, backend, context sweep, power state, and machine before/after.
- Quantization/GGUF quality changes: use `gguf-tools/quality-testing/score_official` and `compare_scores.py`; lower `avg_nll` is better.

Many tests require a local model such as `ds4flash.gguf`. If unavailable, still run build-only checks and report the missing model as a test gap.

Useful test environment overrides:

- `DS4_TEST_MODEL=/path/to/model.gguf ./ds4_test --logprob-vectors`
- `DS4_TEST_VECTOR_FILE=/path/to/official.vec ./ds4_test --logprob-vectors`
- `DS4_TEST_LONG_PROMPT=/path/to/prompt.txt ./ds4_test --long-context`

## Build Targets

- macOS default: `make` builds `ds4`, `ds4-server`, `ds4-bench`, `ds4-eval`, and `ds4-agent` with Metal.
- Linux CUDA DGX Spark / GB10: `make cuda-spark`
- Linux CUDA generic local GPU: `make cuda-generic`
- Explicit CUDA arch: `make cuda CUDA_ARCH=sm_N`
- CPU-only diagnostics: `make cpu`
- Clean outputs: `make clean`

## Documentation Pointers

- `README.md`: user-facing CLI/server/agent/model/backends behavior.
- `CONTRIBUTING.md`: expected correctness and speed regression testing.
- `AGENT.md`: project engineering goals, quality rules, safety notes, and layout.
- `gguf-tools/README.md`: GGUF generation, imatrix, quantization, quality testing.
- `dir-steering/README.md`: steering vectors and runtime options.
- `speed-bench/README.md`: benchmark command patterns and plotting.
- `tests/test-vectors/README.md`: official continuation vectors.

## Safety Notes

- Do not run multiple huge model processes concurrently; instance locking is intentional.
- Avoid large CPU inference runs on macOS because the CPU path has exposed kernel VM failures with very large mappings.
- Prefer short build or Metal smoke checks unless the task specifically requires live model validation.
- Do not download models or dependencies unless the user asked for it or it is clearly required and approved.
