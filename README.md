# Basalt-Thor

A port of [Basalt](https://github.com/jesdga95/basalt), a local LLM inference engine by Jesús Gulfo, to the **NVIDIA Jetson AGX Thor** (Blackwell GPU, compute capability 11.0 / sm_110, Arm64, 128 GB unified memory).

## Why this is a separate repository

Basalt targets Blackwell sm_120 (and sm_121 on GB10), and its [contributing guide](https://github.com/jesdga95/basalt/blob/main/CONTRIBUTING.md#scope) keeps it that way: *"CUDA on Blackwell (sm_120) only"*, and *"No compatibility layers or `#if` branches for anything else"*. Thor is sm_110. Running Basalt on it needs exactly that kind of compatibility layer, so the port is outside Basalt's scope and lives here instead of being sent upstream.

Please report problems with this port here, not to the Basalt project.

## What the port changes

sm_110 lacks the block-scaled warp MMA instructions Basalt's prefill kernels use (`mma.sync … kind::mxf4nvf4` and `kind::mxf8f6f4 … .block_scale`). The port replaces them with equivalent instructions Thor does have:

- [`include/basalt/kernels/bs_mma_compat.cuh`](include/basalt/kernels/bs_mma_compat.cuh)
  - **NVFP4:** E2M1 values are converted to FP16 with the UE4M3 block scale folded in, then multiplied with four m16n8k16 FP16 MMAs.
  - **MXFP8:** the plain E4M3 m16n8k32 MMA, then the result is multiplied by the UE8M0 row and column scales.
- The five call sites switch to the emulation under `BASALT_BS_MMA_EMULATED`, which is defined only when building for sm_110: `src/prefill/moe_fp4.cu`, `fp4_dense.cu`, `fp8_gemm.cu`, `moe_mxfp8.cu` and `include/basalt/kernels/fp8_tma/common.cuh`.
- `cmake/target_arch.cmake` accepts architecture `110`.
- `serve/engine/process.py` allows 60 minutes instead of 15 for the engine to load, for slow disks.
- [`thor/qwen4.sh`](thor/qwen4.sh) is a launcher for Qwen4 on Thor.

Builds for sm_120/121 compile the same code as upstream.

## Model

Only **Qwen4-35B-A3B** (NVFP4 pack `Qwen4-35B-A3B-NVFP4.basalt`, 34 GB, from [jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)) is built and tested on Thor. The other Basalt models are not.

### Tested results on Jetson AGX Thor (T5000)

Test setup:
- **Hardware:** Jetson AGX Thor Developer Kit (Jetson T5000 module), power mode MAXN.
- **Software:** JetPack 7 / L4T R39.2, CUDA 13.2.
- **Server settings:** the launcher's defaults: DFlash 2 drafter with `--spec 4`, 226,144-token context, `--ple-io ram`, one request at a time.
- **Prompts:** slices of Basalt's docs plus "Summarize the text above in detail".
- **Generation:** 256 tokens, greedy, thinking off, streamed.
- **Prefill speed** = prompt tokens ÷ time to first token.
- **Decode speed** = time between the first and last streamed token ÷ (tokens − 1).

| Prompt tokens | Time to first token | Prefill | Decode latency | Decode speed |
|---:|---:|---:|---:|---:|
| 181 | 1.23 s | 147 tok/s | 10.4 ms/token | 96.6 tok/s |
| 818 | 0.59 s | 1,386 tok/s | 7.6 ms/token | 131.9 tok/s |
| 1,475 | 0.66 s | 2,233 tok/s | 9.7 ms/token | 103.1 tok/s |
| 2,705 | 1.24 s | 2,175 tok/s | 8.9 ms/token | 112.3 tok/s |
| 4,781 | 1.98 s | 2,417 tok/s | 10.9 ms/token | 91.5 tok/s |
| 7,606 | 3.05 s | 2,490 tok/s | 9.0 ms/token | 111.6 tok/s |
| 115,265 | 41.3 s | 2,791 tok/s | | |

- **Short prompts:** the first row is the first request after loading, so its time to first token is mostly fixed start-up cost, not prefill.
- **115k-token row:** a single retrieval test (find a code hidden in the prompt; answered correctly). Decode was not timed.
- **Decode speed varies with the drafter's acceptance rate** (65–80% here), not with prompt length.

Coding (thinking off): HumanEval 92.1% and HumanEval+ 88.3% pass@1. Code generation ran at ~180 tok/s.

Perplexity (wikitext-2 test set): **7.54** (7.537 ± 0.053 over 147,900 tokens; 7.535 ± 0.127 on the first 100 chunks; top-1 accuracy 56.2%).
- **Method:** llama.cpp's: 512-token chunks, the first 256 tokens read as context and the next 255 scored. Run through Basalt's own reference-free scoring mode (`score=N` in the engine's serve protocol) on Thor, so it includes the emulated FP4 kernels.
- **Tokenizer:** the pack's own, so the number is comparable only with other runs of this same model.
- **No BF16 comparison:** Basalt publishes no BF16 reference for Qwen4, so how much the NVFP4 compression costs is not measured here. For that, see [docs/precision/qwen4-35b-a3b.md](docs/precision/qwen4-35b-a3b.md).

`--ple-io ram` keeps the model's n-gram table (~11 GB) in RAM. Reading it from disk instead (`direct`, which Basalt picked on its own for this machine's USB 2.0 SSD) measured only 112–332 tok/s prefill and 58–73 tok/s decode (8k context, default drafter settings).

## Build

Requirements:
- JetPack 7 with CUDA 13 (tested with 13.2)
- GCC 13+, CMake 3.24+, Ninja
- Python 3.12+

```sh
git clone https://github.com/ycchiu77/Basalt-Thor && cd Basalt-Thor
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt ninja
export PATH=$PWD/.venv/bin:$PATH CUDACXX=/usr/local/cuda-13.2/bin/nvcc
cmake -S . -B build-thor -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=110 -DBASALT_MODELS=qwen4exp
ninja -C build-thor          # bin/basalt, bin/basalt-bench, bin/basalt-probe, bin/basalt-vision
```

Download the model:

```sh
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

### Tests

```sh
cmake -S . -B build-thor -DBUILD_TESTING=ON && ninja -C build-thor
ctest --test-dir build-thor -j 1 -E '^(pdl_order|ffmpeg_abi_test|batch_graph_memory_test)$'
```

282 of 287 tests pass. The failures are determinism, routing and desktop-GPU checks, not numerics.

> **Warning:** always exclude `batch_graph_memory_test`. It allocates GPU memory until allocation fails. On Thor, GPU and system memory are the same RAM, so the test exhausts it and the machine reboots.

## Run

```sh
thor/qwen4.sh start      # starts in the background and waits until the model is loaded
thor/qwen4.sh status     # prints the URL, e.g. http://<thor-ip>:8080/v1
thor/qwen4.sh log        # follows the server log
thor/qwen4.sh stop
thor/qwen4.sh run        # runs in the foreground instead
```

The launcher's settings can be changed with environment variables. For example, `PORT=8081 CTX=65536 thor/qwen4.sh start`:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | `models/Qwen4-35B-A3B-NVFP4.basalt` | pack to serve |
| `PORT`, `HOST` | `8080`, `0.0.0.0` | listen address (`0.0.0.0` = reachable from the network) |
| `CTX` | `226144` | maximum context, in tokens |
| `SPEC` | `4` | draft tokens per step (DFlash 2); `0` turns drafting off |
| `PLE_IO` | `ram` | where the n-gram table is read from (`ram` or `direct`) |
| `VISION` | `dynamic` | image input; `off` disables it |
| `VRAM_RESERVE_MIB`, `RAM_RESERVE_MIB` | `4096`, `8192` | memory left free for the rest of the system |

Any extra arguments are passed to `basalt serve`. The equivalent direct command is:

```sh
bin/basalt serve models/Qwen4-35B-A3B-NVFP4.basalt --host 0.0.0.0 --port 8080 \
  --max-context 226144 --spec 4 --ple-io ram --vision dynamic \
  --vram-reserve-mib 4096 --ram-reserve-mib 8192
```

The server speaks the OpenAI API (`/v1/chat/completions`) and the Anthropic API (`/v1/messages`). With `HOST=0.0.0.0` and no API key, anyone on the network can use it, so on untrusted networks add `--api-key <key>` (e.g. `thor/qwen4.sh start --api-key <key>`) or use `HOST=127.0.0.1`.

Loading time depends on the disk: about 15 minutes for the 34 GB pack from a disk reading ~40 MB/s.

For everything else (configuration, API, model details), see [Basalt's documentation](https://github.com/jesdga95/basalt/tree/main/docs), which is also included in `docs/` here. Model page: [docs/models/qwen4-35b-a3b.md](docs/models/qwen4-35b-a3b.md).

## License

MIT, the same as upstream: see [LICENSE](LICENSE). This port builds on:

- [Basalt](https://github.com/jesdga95/basalt), Copyright (c) 2026 Jesús Gulfo, MIT
- [Strata](https://github.com/Niko1221/Strata), the project Basalt forks, MIT

All credit for the engine goes to their authors.
