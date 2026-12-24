# Reproducible setup

Python 3.12+, Git, curl, and a SHA-256 utility. Model files total about 2.44 GB.
Keep them and the native binaries outside the Git source tree or under its
ignored `.cache/`. Do not use an arbitrary executable or a third-party model
mirror. The harness verifies GGUF content before loading and requires matching
llama.cpp build information.

## Linux x86-64 CPU baseline (cloud or local)

From the source checkout, acquire the [pinned official release asset](https://github.com/ggml-org/llama.cpp/releases/tag/b13649).
Verify before extraction:

```sh
mkdir -p .cache/llama-bin
curl --proto '=https' --proto-redir '=https' -fL \
  https://github.com/ggml-org/llama.cpp/releases/download/b13649/llama-b13649-bin-ubuntu-x64.tar.gz \
  -o .cache/llama-b13649.tar.gz
printf '%s  %s\n' \
  38bfe6d8a6bd08f954b5b823269228d437b2a45d6aacc37ebde9e029a805bbd1 \
  .cache/llama-b13649.tar.gz | sha256sum -c -
tar -xf .cache/llama-b13649.tar.gz -C .cache/llama-bin
find .cache/llama-bin -name llama-bench -type f
```

The explicit fetch can be resumed by rerunning it when the publisher accepts
HTTP byte ranges. Add `--format Q4_K_M` to fetch only one format. If an oversized
or invalid partial is reported, remove the named local file before fetching again.

Use the **directory containing** both `llama-bench` and `llama-server` as
`--bin-dir`. Some releases add a directory level. If a shell reports missing
system libraries, use the matching Ubuntu release environment or build from
the upstream SHA below. Do not add random binaries to fix host dependencies.

```sh
python -m viedgebench fetch --models .cache/models
python -m viedgebench run --models .cache/models --bin-dir /path/to/bin \
  --threads 2 --gpu-layers 0 --output .cache/linux-cpu.json
```

Run from a stable power mode with as little competing workload as possible;
record device and clock/affinity conditions separately. For a quick check after
fetching, add `--format Q4_K_M --stage throughput`. A partial run contains
only its completed rows.

## Building the same source

```sh
git clone https://github.com/ggml-org/llama.cpp.git .cache/llama-src
git -C .cache/llama-src checkout --detach 0dc1839057881c3e00f5dcfc8f957153586b2d6d
cmake -S .cache/llama-src -B .cache/llama-build -DCMAKE_BUILD_TYPE=Release
cmake --build .cache/llama-build --config Release --parallel 2 --target llama-bench llama-server
```

Use the build's `bin/` directory. For a separately labeled NVIDIA run with an
installed toolkit and a supported runtime, add `-DGGML_CUDA=ON` to the CMake
configure step and provide explicit `--gpu-layers`. Verify the reported
backend/offload before interpreting results. A CPU result is not a GPU result.

## K501UX, Desktop and Apple silicon

- **K501UX Ubuntu:** start with two threads and `--gpu-layers 0` on the existing
  Linux environment. Run FP16 last or in an isolated batch if the machine
  also serves workloads. Monitor available host memory with `free -h`;
  don't infer a performance or energy figure from machine specifications.
- **Windows Desktop:** start with Ubuntu in WSL2 for the exact Linux command;
  record WSL2 and use CPU-only for comparison. A separately labeled Vulkan run
  requires a matching official package or build and the host's supported driver.
  Do not interpret CPU results as Radeon performance.
- **Apple silicon Mac:** use the [official arm64 package](https://github.com/ggml-org/llama.cpp/releases/download/b13649/llama-b13649-bin-macos-arm64.tar.gz),
  verify SHA-256 using `shasum -a 256` and the arm64 hash in
  [the lock](../config/llama.cpp.json), then choose `--gpu-layers 0` for a CPU
  baseline. Metal offload is a separately labeled run. Linux VmHWM is not
  available here, so the RSS result is null.

## Google Colab (optional)

The [notebook](../notebooks/vi_edge_bench.ipynb) is a manual recipe; it was not
run on a shared account. The default is a CPU runtime. Read each cell before
running it: the explicit setup downloads a pinned archive and up to 2.44 GB of
model files, and inference may consume runtime allowance. No account tokens or
Drive mount are needed. A separately labeled CUDA run requires explicitly
selecting a GPU runtime and building the pinned source with CUDA enabled; the
CPU notebook cannot demonstrate GPU throughput.

For a small GPU-only diagnostic, use the separately labeled
[Q4_K_M GPU pilot notebook](../notebooks/vi_edge_bench_gpu_pilot.ipynb).
It does not download FP16 or Q8_0, uses the official CUDA 12.8 release with
checksum verification, and checks the detected device before running. Minimum
download is about 0.75 GB (binary and Q4); the optional upstream CUDA runtime
bundle raises that to about 1.34 GB. Confirm driver compatibility before
spending runtime allowance. Throughput only; no GPU quality or energy claims.

## Counterbalanced, same-host CPU comparison

Use the official pins above and run all three precision formats in one
sequential command after downloading and verifying every artifact. Record
competing workload, power/affinity and GPU/CPU conditions rather than assuming
they are equivalent to historical pilots.

```sh
python -m viedgebench fetch --models .cache/models
python -m viedgebench run --models .cache/models --bin-dir /path/to/bin \
  --threads 2 --gpu-layers 0 --quality-protocol counterbalanced-v2 \
  --output .cache/counterbalanced-cpu.json
python -m viedgebench report .cache/counterbalanced-cpu.json \
  --markdown .cache/counterbalanced-cpu.md
```

The same seeded 72-presentation schedule is shared across formats. The default
`fixed-v1` stays available to reproduce earlier results. When a format times
out or fails verification, the output includes only fully completed formats;
do not interpret it as a complete comparison. A CPU run cannot establish GPU
VRAM, device power, or end-to-end performance.
