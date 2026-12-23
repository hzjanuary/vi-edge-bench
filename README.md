# ViEdgeBench

A reproducible, local benchmark for the trade-offs between FP16 and quantized
Vietnamese LLM inference. The harness is designed to compare official Qwen2.5-0.5B-Instruct
FP16, Q8_0, and Q4_K_M GGUF variants from one publisher revision using pinned
llama.cpp. No model weights, external benchmark data, cloud tokens, or personal
infrastructure are part of this source repository.

The original **24-question synthetic Vietnamese screen** is useful for checking
the harness and observing format differences. It is not VMLU, a Vietnamese
population estimate, or a basis for broad model-quality recommendations.

## Quick start

Python 3.12+; no Python runtime dependencies. The offline tooling smoke does not
load a model or infer. Model download is a separate explicit step.

```sh
python -m unittest discover -s tests -v
python -m viedgebench smoke
# After preparing the pinned llama.cpp binaries; see the setup guide below:
python -m viedgebench fetch --models .cache/models
python -m viedgebench run --models .cache/models --bin-dir .cache/llama-bin \
  --output .cache/run.json
python -m viedgebench report .cache/run.json --markdown .cache/report.md \
  --svg .cache/decode.svg
```

[Reproducible setup for Linux, Colab, Desktop and Mac](docs/setup.md) ·
[Methods, license provenance, and limits](docs/methodology.md) ·
[Colab CPU notebook](notebooks/vi_edge_bench.ipynb) · [Optional single-model GPU pilot](notebooks/vi_edge_bench_gpu_pilot.ipynb)

## First measured baseline

A single cloud CPU run on an AMD EPYC 7763 guest (2 threads, no GPU layers)
measured Q4_K_M at **54.16 prefill tok/s** and **22.44 decode tok/s**, with
**589.46 MiB** server peak RSS during the synthetic screen. Strict exact
choice was **8/24**, including 3 invalid outputs counted wrong. The five timing
repetitions fluctuated (sample SD 13.17 prefill and 5.38 decode tok/s), so this
is a pilot, not a stable capacity estimate.

[Measured report](results/cloud-cpu-q4-pilot.md) ·
[Raw measured JSON](results/cloud-cpu-q4-pilot.json) ·
[Decode chart](results/cloud-cpu-q4-decode.svg)

**FP16 and Q8_0 were not measured in this pass.** Their transfers did not
finish within the cloud budget; there is no speedup or quality-difference
conclusion yet. No GPU, device-specific, or energy numbers are reported.

## Colab T4 portability attempt (2026-12-23)

The published Q4_K_M model was checksum-verified in a disposable Colab GPU
runtime. The pinned llama.cpp b13649 CUDA build, with the official CUDA 12.8
runtime bundle, enumerated one Tesla T4 (compute capability 7.5) on driver
580.82.07 (CUDA driver API 13.0). Offline source smoke passed.

The throughput command with 99 GPU layers, 2 CPU threads, pp128/tg32, batch
512, ubatch128 and five repetitions timed out after 120 seconds. A separate
one-repetition diagnostic using the same parameters also timed out after
60 seconds. No valid timing JSON was produced, so these attempts are not
included in measured results or treated as zero throughput. The disposable
runtime was disconnected; no model weights or private notebook are published.

## What is measured

- **Prefill and decode:** separate llama-bench token/s samples. They exclude
  tokenization and sampling, so neither is end-to-end request latency.
- **Question accuracy:** greedy, strict A/B/C output on a fixed synthetic set,
  scored with an explicit invalid-output count.
- **Memory:** file size and Linux process peak RSS during the quality server run.
  Peak RSS is not total machine RAM or VRAM. A missing measurement stays blank.
- **Energy:** not measured. No watts, joules, other devices, or GPU results are
  inferred from these runs.

All outbound downloads are explicit and use publisher-pinned artifacts. Inference
needs only the local model and the local llama.cpp server bound to 127.0.0.1.
Offline CI validates fixture/scoring behavior and source hygiene without downloading
or executing a model.
