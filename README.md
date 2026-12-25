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
  --quality-protocol counterbalanced-v2 --output .cache/run.json
python -m viedgebench report .cache/run.json --markdown .cache/report.md \
  --svg .cache/decode.svg
```

[Reproducible setup for Linux, Colab, Desktop and Mac](docs/setup.md) ·
[Methods, license provenance, and limits](docs/methodology.md) ·
[Colab CPU notebook](notebooks/vi_edge_bench.ipynb) · [Optional single-model GPU pilot](notebooks/vi_edge_bench_gpu_pilot.ipynb)

## Counterbalanced comparison protocol

The optional `counterbalanced-v2` protocol evaluates each of the same 24
synthetic questions in three deterministic cyclic option placements (72
presentations). Predictions are mapped back to canonical answers, and each
format uses the identical ordered prompt manifest. This reports strict
placement accuracy, invalid outputs, position-specific counts, all-three-
correct questions and semantic consistency. See the
[protocol details](docs/methodology.md#counterbalanced-screening-protocol-v2)
for interpretation; 72 presentations do not mean 72 independent questions.
The earlier `fixed-v1` protocol remains the default for backward compatibility.
Historical results below retain their original protocol.

## Measured same-host CPU comparison (2026-12-25, ICT)

All three official GGUF files and the official llama.cpp b13649 CPU bundle
passed the pinned SHA-256 checks before a single sequential run:
Q4_K_M → Q8_0 → FP16. AMD EPYC 9V45 cloud Linux guest, two threads restricted
to logical CPUs 7 and 8, five native repetitions per phase (pp128/tg32),
batch 512, microbatch 128, no GPU layers, same greedy seed and
counterbalanced-v2 ordered prompts. The raw file retains the settings,
sample speeds, timestamps, per-trial canonical predictions, and schedule
hash; no prior pilot is pooled into this comparison.

| Format | Prefill tok/s | Decode tok/s | Peak server RSS MiB | Strict choices | Invalid | All placements correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 215.00 | 53.44 | 1319.59 | 25/72 | 1 | 0/24 |
| Q8_0 | 375.07 | 70.60 | 757.11 | 25/72 | 1 | 1/24 |
| Q4_K_M | 334.63 | 70.31 | 611.12 | 25/72 | 9 | 0/24 |

Q4 had the lowest observed process peak RSS; Q8 was about 24% higher,
while Q8 and Q4 decode means were close in this single run. All three variants scored 25/72 strict
placements (34.7%, near the fixed-letter 24/72 baseline). The displayed C
prediction dominated across formats (FP16 63/72, Q8 64/72, Q4 52/72).
Q4 also produced more invalid outputs (12.5%, versus 1.4% for FP16 and Q8).
Equal strict scores do not establish equivalence between precision variants.
Matching outcomes reveals that FP16 and Q4 differed on ten presentations:
five correct only in FP16 and five correct only in Q4. Across the 24
questions, each had more correct placements on five questions and tied
on fourteen. Q4 had eight additional invalid responses on presentations
that yielded valid choices in FP16 and Q8. The paired report below retains
all invalid responses in the strict denominator; it does not infer
population-level significance from the disclosed fixture.
These findings diagnose position
bias and poor cross-placement consistency even in FP16, rather than
establishing a Vietnamese quality advantage for any quantization.
Five native timing samples are not repeated independent host sessions;
shared VM scheduling, fixed execution order, and cache effects were not
fully controlled. No GPU, VRAM, energy, generalization or broad speedup
claims follow from this run.

[Measured report](results/cloud-cpu-counterbalanced-v2.md) ·
[Raw measurements](results/cloud-cpu-counterbalanced-v2.json) ·
[Decode chart](results/cloud-cpu-counterbalanced-v2-decode.svg)

## First measured baseline

A single cloud CPU run on an AMD EPYC 7763 guest (2 threads, no GPU layers)
measured Q4_K_M at **54.16 prefill tok/s** and **22.44 decode tok/s**, with
**589.46 MiB** server peak RSS during the synthetic screen. Strict exact
choice was **8/24**, including 3 invalid outputs counted wrong. The five timing
repetitions fluctuated (sample SD 13.17 prefill and 5.38 decode tok/s), so this
is a pilot, not a stable capacity estimate.

The fixed answers are balanced (8 each for A, B and C). Recounting the
published item-level predictions gives A: 0, B: 4, C: 17, invalid: 3.
The strict score of 8/24 (33.3%) equals an always-one-letter baseline on
this set. This concentration is a format/position-skew diagnostic for a
single CPU run, not evidence of a quantization effect or a GPU quality score.
A controlled comparison should rotate option positions and map predictions
back to semantic answers, counting the 24 underlying questions only once.

[Measured report](results/cloud-cpu-q4-pilot.md) ·
[Raw measured JSON](results/cloud-cpu-q4-pilot.json) ·
[Decode chart](results/cloud-cpu-q4-decode.svg)

**FP16 and Q8_0 were not measured in this pass.** Their transfers did not
finish within the cloud budget; there is no speedup or quality-difference
conclusion yet. The separate Colab T4 diagnostic below is not directly
comparable to this CPU baseline. No energy numbers are reported.

## Colab T4 pilot (2026-12-23)

The published Q4_K_M model was checksum-verified in a disposable Colab GPU
runtime. The pinned llama.cpp b13649 CUDA build, with the official CUDA 12.8
runtime bundle, enumerated one Tesla T4 (compute capability 7.5) on driver
580.82.07 (CUDA driver API 13.0). Offline source smoke passed.

The throughput command with 99 GPU layers, 2 CPU threads, pp128/tg32, batch
512, ubatch128 and five repetitions timed out after 120 seconds. A separate
one-repetition diagnostic using the same parameters also timed out after
60 seconds. No valid timing JSON was produced, so these attempts are not
included in measured results or treated as zero throughput. That disposable
runtime was disconnected.

### Cold decode diagnostic (second disposable runtime)

The same pinned publisher model and CUDA build (b13649, revision `0dc183905`)
were verified again, with the official CUDA 12.8 runtime. On an Intel Xeon
2.00 GHz Colab guest with a Tesla T4, this single-repeat, deliberately
unwarmed diagnostic used `-p 0 -n 8 -b 32 -ub 32 -r 1 -t 2 --no-warmup`,
changing only the requested GPU layer count. Both native commands exited 0.

| Execution | Requested GPU layers | Generated tokens | Time (s) | Decode (tok/s) |
|---|---:|---:|---:|---:|
| CPU control | 0 | 8 | 0.445223 | 17.968511 |
| CUDA control | 99 | 8 | 73.274582 | 0.109178 |

The CUDA log reported a CUDA0 compute buffer (4.72 MiB), confirming device
execution rather than enumeration alone. The GPU diagnostic was unusually
slow; this cold, eight-token, single-sample result cannot establish steady-state
throughput, GPU speedup, or quantization quality. In particular, initialization
and cold-path overhead cannot be separated from this measurement. The result is
not directly comparable to the earlier five-repeat CPU baseline.

### Warm five-repeat throughput (second disposable runtime)

A subsequent native run with the standard warmup enabled, the same verified
Q4_K_M model, and `-p 128 -n 32 -r 5 -ngl 99 -t 2 -b 512 -ub 128`
completed successfully within the 200-second process budget (exit code 0).
The log confirmed **25/25 layers offloaded to GPU** and a CUDA0 model buffer
of **373.73 MiB** (not total peak VRAM). Both test rows contained five samples.

| Test | Mean tok/s | Sample SD tok/s | Individual tok/s samples |
|---|---:|---:|---|
| Prefill (pp128) | 4801.584205 | 447.185875 | 4277.33, 4742.80, 4739.62, 4730.54, 5517.63 |
| Decode (tg32) | 287.490091 | 36.633914 | 221.965, 303.027, 304.477, 304.280, 303.701 |

Mean native timing was 26,835,289 ns (pp128) and 113,079,832 ns (tg32).
Raw elapsed-nanosecond samples respectively:
`[29925188, 26988278, 27006375, 27058233, 23198373]` and
`[144166783, 105601059, 105098130, 105166435, 105366754]`.
The first decode sample was lower than the following four. These are warmed
benchmark timings, not end-to-end latency; an earlier cold run and two timed-out
attempts demonstrate that startup overhead can be substantial. This is one T4
session on a different host from the CPU pilot, not a controlled CPU/GPU
speedup estimate. FP16, Q8_0, peak GPU VRAM, energy, and GPU quality were not
measured. The disposable GPU runtime was disconnected after saving its output.

No model weights or private notebook are published.

## What is measured

- **Prefill and decode:** separate llama-bench token/s samples. They exclude
  tokenization and sampling, so neither is end-to-end request latency.
- **Question accuracy:** greedy, strict A/B/C output on a fixed synthetic set,
  scored with an explicit invalid-output count.
- **Memory:** file size and Linux process peak RSS during the quality server run.
  Peak RSS is not total machine RAM or VRAM. A missing measurement stays blank.
- **Energy:** not measured. No watts, joules, or other-device results are
  inferred from these runs. The separate cold T4 diagnostic is reported as
  observed, not as an estimate of stable GPU capacity.

All outbound downloads are explicit and use publisher-pinned artifacts. Inference
needs only the local model and the local llama.cpp server bound to 127.0.0.1.
Offline CI validates fixture/scoring behavior and source hygiene without downloading
or executing a model.
