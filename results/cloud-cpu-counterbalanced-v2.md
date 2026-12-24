# Measured results

Reported device: AMD EPYC 9V45 96-Core Processor (Linux x86_64); 2 threads, 0 GPU layers requested.

llama.cpp commit: `0dc1839057881c3e00f5dcfc8f957153586b2d6d`. Model weights and the benchmark dataset are pinned in the run metadata.

| Format | GGUF MiB | Prefill tok/s | Decode tok/s | Server peak RSS MiB | Exact choices | Invalid outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 1207.76 | 215.00 | 53.44 | 1319.59 | 25/72 | 1 |
| Q8_0 | 644.41 | 375.07 | 70.60 | 757.11 | 25/72 | 1 |
| Q4_K_M | 468.64 | 334.63 | 70.31 | 611.12 | 25/72 | 9 |

Throughput uses llama-bench pp128 and tg32 with 5 samples per phase. RSS is Linux VmHWM of llama-server during the synthetic quality run, not machine RAM or GPU VRAM. Energy was not measured.

The quality figures describe an original synthetic fixed-choice screening fixture only; they are not a population estimate for Vietnamese quality. See the full JSON for per-item predictions, throughput repetitions and hardware metadata.

## Counterbalanced option-position diagnostic

24 unique questions, 72 presentations; same ordered prompt hash for all formats: `c4871caeb2a78bd632cb525e1b579c886e0b47a76efae0ac8af16ff70265da2a`.

| Format | Gold A correct | Gold B correct | Gold C correct | All three correct (questions) | Valid and semantically consistent (questions) |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 0/24 | 4/24 | 21/24 | 0/24 | 0/24 |
| Q8_0 | 2/24 | 2/24 | 21/24 | 1/24 | 1/24 |
| Q4_K_M | 1/24 | 5/24 | 19/24 | 0/24 | 0/24 |

Each question contributes three cyclic answer placements, not three independent questions. An always-one-letter predictor scores exactly one placement per question (33.3%) but has zero all-three-correct and zero canonical-consistent-valid questions. Consistency alone does not establish correctness. No population inference.
