# Methodology and provenance

## Reproducibility anchors

| Component | Source | License and pin |
| --- | --- | --- |
| Qwen2.5-0.5B-Instruct GGUF | [Official Qwen revision](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | [Apache-2.0](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/LICENSE); SHA-256 and size for each variant in [models lock](../config/models.json). |
| llama.cpp | [Official release b13649](https://github.com/ggml-org/llama.cpp/releases/tag/b13649) | [MIT at 0dc1839](https://github.com/ggml-org/llama.cpp/blob/0dc1839057881c3e00f5dcfc8f957153586b2d6d/LICENSE); archive hashes and exact source commit in [runtime lock](../config/llama.cpp.json). |
| Synthetic Vietnamese screen | [Included JSONL](../data/vi-synthetic-v1.jsonl) | MIT under this repository's license; independently written fixture, no copied questions or user records. |

The official variant files are from the same publisher revision. Their precision
labels describe weight representation, not accumulator precision or KV-cache
precision. The repository does not redistribute upstream weights or binaries.
The upstream model card tags the checkpoint as English; Vietnamese behavior is
an experimental outcome, not a publisher guarantee.

## Throughput

The default runs native llama-bench once per format with two inference threads,
no GPU offload, batch 512, microbatch 128, five repetitions per phase, pp128 and tg32. These are controlled
synthetic token microbenchmarks, not Vietnamese-token-only throughput. The
runner checks the exact build short hash and measured batch parameters in
llama-bench output; JSON retains individual token/s and reports sample mean and
standard deviation. Compare the hardware, runtime build, flags and backend
before comparing two runs. See the
[upstream llama-bench documentation](https://github.com/ggml-org/llama.cpp/blob/0dc1839057881c3e00f5dcfc8f957153586b2d6d/tools/llama-bench/README.md)
for the distinction between prefill, generation, and end-to-end latency.
Publisher builds can differ from local recompiles even with the same commit.
The run file captures backend, CPU/GPU strings and reported batch/ubatch per
phase when available.

## Synthetic quality screen

Twenty-four short Vietnamese multiple-choice items: eight context questions,
eight language questions, and eight arithmetic/ordering questions. Each of the
three answer labels is correct eight times overall. Each item is presented
unchanged to each variant with the same Qwen ChatML wrapper, temperature zero,
seed 23, a 1,024-token single-slot context, disabled prompt caching, and at most
12 generated answer tokens. The runner accepts only one exact answer letter
(case-insensitive, surrounding space and a trailing period or right
parenthesis permitted). Unparseable output is counted as invalid and wrong;
it is never repaired by a model or fuzzy judge. Raw generations are not saved.
The question file and each per-item result make the scores auditable.

The prompts are an intentionally small, synthetic developer fixture, not a
blinded test, independent inter-rater evaluation, culturally representative
corpus, or a broad Vietnamese benchmark such as VMLU. No significance claim or
accuracy extrapolation is made. A one-item change moves aggregate accuracy by
4.17 percentage points. Advanced long-context, real-device power, multilingual
robustness, and user task preference are future work.

## Memory and energy

The runner records the file size in bytes from a verified model manifest and,
on Linux, reads the local server's VmHWM from /proc after the quality screen.
This is peak resident process memory including resident file-backed weights,
not allocated machine RAM, cold start memory, VRAM, or energy. A non-Linux or
unavailable RSS reading becomes null rather than zero. No wattage or joules
were measured. Side-by-side tables only compare data present in the run file.

## Counterbalanced screening protocol (v2)

Use `--quality-protocol counterbalanced-v2` for a controlled comparison that
removes the fixed mapping of an item to a displayed answer letter. The
untouched original 24-item screening fixture is the fixed evaluation set;
there are no training or tuning items, and this is not an external holdout.
For each question, a seed-and-item-ID SHA-256 ranking chooses an initial
permutation; three cyclic rotations put each canonical option into each
displayed position exactly once. The trials are interleaved by a separate
deterministic SHA-256 ranking. This yields 72 total presentations across 24
unique questions, with 24 gold answers at each of A, B and C.

Each format receives the same ordered prompts with the same seed, model
revision, runtime build, and inference settings. The output records each
trial's order mapping, canonical answer/prediction, strict displayed-letter
score, invalid count, gold-position-specific counts, displayed prediction
frequency and the SHA-256 digest of the ordered prompt manifest. Raw generated
text is not stored. An invalid answer remains invalid after remapping.

Question-level diagnostics independently report all-three-correct,
all-three-valid, and all-three-valid-and-same-canonical-option. Always choosing
A yields 24/72 placements correct (exactly one per question), zero all-three-
correct questions, and zero semantic-consistency questions. A model may be
consistent yet wrong. The 72 presentations are correlated within each of the
24 questions, so no independent-sample confidence intervals or population
claims are appropriate. Cyclic rotations balance positions; they do not
enumerate all six distractor orderings. The protocol is separate from the
historical fixed-v1 pilot and must not be pooled with it.


### Fixed-v1 evidence validation

Reports audit archived fixed-v1 quality evidence against the bundled fixture
SHA-256, ordered per-item records, and recomputed strict scores. New fixed-v1
artifacts additionally carry an ordered prompt manifest, which is checked when
present. Historical fixed-v1 files predate this manifest and remain reportable;
no manifest or raw model output is reconstructed for them. This is an integrity
check on recorded parsed predictions, not independent verification of inference.

### Paired outcome diagnostic

The report pairs formats only within the same ordered trial manifest and
checks the bundled fixture SHA-256 and regenerated ordered prompt manifest
from the recorded seed, then recomputes every trial row and score aggregate
from the stored parsed predictions. A mismatch stops report generation.
This is an integrity and reproducibility check, not proof that predictions
were generated by a model. It reports both-correct,
left-only-correct, right-only-correct, and neither-correct presentations,
plus the count of questions with more correct placements in either format
or a tie. Invalid outcomes are counted as strict errors and tabulated
separately as shared or format-specific. Comparing only valid responses
would condition on a format-dependent outcome and can obscure failures.
These counts are descriptive: the public synthetic questions were not
randomly sampled and the within-question placements are dependent. Do not
interpret equal totals or a symmetric discordance count as evidence of
equivalence; a fresh, independently designed holdout and prespecified
analysis would be necessary for a broader quality comparison.
