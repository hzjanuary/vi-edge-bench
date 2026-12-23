# Measured results

Reported device: AMD EPYC 7763 64-Core Processor (Linux x86_64); 2 threads, 0 GPU layers requested.

llama.cpp commit: `0dc1839057881c3e00f5dcfc8f957153586b2d6d`. Model weights and the benchmark dataset are pinned in the run metadata.

| Format | GGUF MiB | Prefill tok/s | Decode tok/s | Server peak RSS MiB | Exact choices | Invalid outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 468.64 | 54.16 | 22.44 | 589.46 | 8/24 | 3 |

Throughput uses llama-bench pp128 and tg32 with 5 samples per phase. RSS is Linux VmHWM of llama-server during the synthetic quality run, not machine RAM or GPU VRAM. Energy was not measured.

The quality figures describe an original synthetic fixed-choice screening fixture only; they are not a population estimate for Vietnamese quality. See the full JSON for per-item predictions, throughput repetitions and hardware metadata.
