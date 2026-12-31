import copy
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from viedgebench.report import markdown, paired_diagnostics, read_measured, svg
from viedgebench.runner import (
    BenchError, ROOT, choice, config, dataset, metrics_from_bench, render_prompt,
    request, summarize, verify_model, counterbalanced_trials, summarize_counterbalanced, trial_manifest,
)


class BenchTests(unittest.TestCase):
    def test_original_fixture_is_balanced_and_template_contains_no_answer(self):
        items = dataset()
        self.assertEqual(Counter(item["answer"] for item in items), {"A": 8, "B": 8, "C": 8})
        self.assertEqual(len({item["id"] for item in items}), 24)
        for item in items:
            prompt = render_prompt(item)
            self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))
            self.assertTrue(all(f"{letter}. " in prompt for letter in "ABC"))

    def test_strict_scoring_no_guessing_from_prose(self):
        for text, expected in [(" A ", "A"), ("b.", "B"), ("C)", "C"),
                               ("A, B", None), ("Answer: C", None), ("D", None), ("", None)]:
            self.assertEqual(choice(text), expected)
        rows = dataset()
        score = summarize(rows, [i["answer"] for i in rows[:-1]] + [None])
        self.assertEqual(score["scores"]["all"], {"n": 24, "correct": 23, "invalid": 1})
        with self.assertRaises(BenchError):
            summarize(rows, [])

    def test_counterbalanced_schedule_balances_every_item_and_is_reproducible(self):
        items = dataset()
        trials, manifest = trial_manifest(items, 23, "counterbalanced-v2")
        other, same = trial_manifest(items, 23, "counterbalanced-v2")
        self.assertEqual(trials, other)
        self.assertEqual(manifest, same)
        self.assertEqual(manifest["schedule_sha256"],
                         "c4871caeb2a78bd632cb525e1b579c886e0b47a76efae0ac8af16ff70265da2a")
        self.assertEqual(len(trials), 72)
        self.assertEqual(len({r["trial_id"] for r in trials}), 72)
        self.assertNotEqual(manifest["schedule_sha256"],
                            trial_manifest(items, 24, "counterbalanced-v2")[1]["schedule_sha256"])
        for item in items:
            rows = [r for r in trials if r["id"] == item["id"]]
            self.assertEqual(Counter(r["answer"] for r in rows), {c: 1 for c in "ABC"})
            for canonical in "ABC":
                self.assertEqual({r["canonical_order"].index(canonical) for r in rows}, {0, 1, 2})
            for r in rows:
                self.assertEqual(r["options"]["ABC".index(r["answer"])],
                                 item["options"]["ABC".index(item["answer"])])
        fixed, fixed_meta = trial_manifest(items, 23, "fixed-v1")
        self.assertEqual(fixed, items)
        self.assertEqual(fixed_meta["presentations"], 24)

    def test_counterbalanced_scoring_distinguishes_position_and_content(self):
        rows = counterbalanced_trials(dataset(), 23)
        always_a = summarize_counterbalanced(rows, ["A"] * len(rows))
        self.assertEqual(always_a["scores"]["all"], {"n": 72, "correct": 24, "invalid": 0})
        self.assertEqual(always_a["question_level"],
                         {"n": 24, "all_three_correct": 0, "all_three_valid": 24,
                          "canonical_consistent_valid": 0})
        self.assertEqual(always_a["displayed_gold_position"]["A"]["correct"], 24)
        self.assertEqual(always_a["displayed_gold_position"]["B"]["correct"], 0)
        perfect = summarize_counterbalanced(rows, [r["answer"] for r in rows])
        self.assertEqual(perfect["question_level"],
                         {"n": 24, "all_three_correct": 24, "all_three_valid": 24,
                          "canonical_consistent_valid": 24})
        self.assertEqual([r["canonical_prediction"] for r in perfect["items"]],
                         [r["canonical_answer"] for r in perfect["items"]])
        wrong_but_consistent = ["ABC"[r["canonical_order"].index(
            "ABC"[("ABC".index(r["canonical_answer"]) + 1) % 3])] for r in rows]
        wrong = summarize_counterbalanced(rows, wrong_but_consistent)
        self.assertEqual(wrong["question_level"]["canonical_consistent_valid"], 24)
        self.assertEqual(wrong["question_level"]["all_three_correct"], 0)
        invalid = summarize_counterbalanced(rows, [None] + [r["answer"] for r in rows[1:]])
        self.assertEqual(invalid["scores"]["all"]["invalid"], 1)
        self.assertEqual(invalid["question_level"]["all_three_correct"], 23)
        self.assertEqual(invalid["question_level"]["canonical_consistent_valid"], 23)
        with self.assertRaises(BenchError):
            summarize_counterbalanced(rows[:-1], ["A"] * 71)

    def test_counterbalanced_report_exposes_partial_results_and_position_scores(self):
        trials, manifest = trial_manifest(dataset(), 23, "counterbalanced-v2")
        result = {
            "host": {"cpu_reported": "Fixture only", "system": "Linux", "machine": "x86_64"},
            "settings": {**config(), "seed": 23}, "llama_cpp": "test-only",
            "dataset_sha256": hashlib.sha256((ROOT / "data" / "vi-synthetic-v1.jsonl").read_bytes()).hexdigest(),
            "quality_protocol": manifest, "requested_formats": ["Q4_K_M", "FP16"],
            "formats": {"Q4_K_M": {"model_bytes": 1,
                "quality": {**summarize_counterbalanced(trials, ["A"] * 72),
                            "server_peak_rss_kib": None}}},
        }
        rendered = markdown(result)
        self.assertIn("Partial run", rendered)
        self.assertIn("24/72", rendered)
        self.assertIn("| Q4_K_M | 24/24 | 0/24 | 0/24 | 0/24 | 0/24 |", rendered)

    def test_published_counterbalanced_evidence_recomputes_from_trials(self):
        result = read_measured(ROOT / "results" / "cloud-cpu-counterbalanced-v2.json")
        items, expected = trial_manifest(dataset(), result["settings"]["seed"], "counterbalanced-v2")
        self.assertEqual(result["quality_protocol"], expected)
        self.assertEqual(result["dataset_sha256"],
                         hashlib.sha256((ROOT / "data" / "vi-synthetic-v1.jsonl").read_bytes()).hexdigest())
        self.assertEqual(result["host"]["cpu_affinity"], [7, 8])
        self.assertEqual(result["settings"]["gpu_layers"], 0)
        self.assertEqual(set(result["formats"]), {"FP16", "Q8_0", "Q4_K_M"})
        lock = json.loads((ROOT / "config" / "models.json").read_text())
        for label, row in result["formats"].items():
            self.assertEqual(row["model_sha256"], lock["formats"][label]["sha256"])
            measured = row["quality"]
            self.assertEqual([r["trial_id"] for r in measured["items"]],
                             [r["trial_id"] for r in items])
            rescored = summarize_counterbalanced(items, [r["prediction"] for r in measured["items"]])
            self.assertEqual(rescored, {k: v for k, v in measured.items() if k != "server_peak_rss_kib"})
            self.assertGreater(measured["server_peak_rss_kib"], 0)
            self.assertEqual(row["throughput"]["prefill"]["n_gpu_layers_reported"], 0)
            self.assertEqual(row["throughput"]["decode"]["n_gpu_layers_reported"], 0)
            self.assertEqual(len(row["throughput"]["prefill"]["samples_tokens_sec"]), 5)
            self.assertEqual(len(row["throughput"]["decode"]["samples_tokens_sec"]), 5)

    def test_paired_diagnostics_reveal_disagreement_at_equal_totals(self):
        path = ROOT / "results" / "cloud-cpu-counterbalanced-v2.json"
        result = read_measured(path)
        rows = { (r["left"], r["right"]): r for r in paired_diagnostics(result) }
        fp16_q4 = rows[("FP16", "Q4_K_M")]
        self.assertEqual(
            [fp16_q4[k] for k in ("both_correct", "left_only_correct",
                "right_only_correct", "neither_correct", "left_more_questions",
                "right_more_questions", "tied_questions", "both_invalid",
                "left_only_invalid", "right_only_invalid")],
            [20, 5, 5, 42, 5, 5, 14, 1, 0, 8],
        )
        self.assertEqual(rows[("FP16", "Q8_0")]["tied_questions"], 20)
        self.assertEqual(rows[("Q8_0", "Q4_K_M")]["right_only_invalid"], 8)
        self.assertIn("## Paired outcome diagnostic", markdown(result))
        bad = copy.deepcopy(result)
        bad["formats"]["FP16"]["quality"]["items"].reverse()
        with self.assertRaisesRegex(BenchError, "manifests differ"):
            paired_diagnostics(bad)
        bad = copy.deepcopy(result)
        bad["formats"]["FP16"]["quality"]["items"].pop()
        with self.assertRaisesRegex(BenchError, "Incomplete"):
            paired_diagnostics(bad)
        self.assertEqual(paired_diagnostics({"quality_protocol": {"name": "fixed-v1"}}), [])

    def test_report_rejects_corrupted_counterbalanced_evidence(self):
        source = read_measured(ROOT / "results" / "cloud-cpu-counterbalanced-v2.json")
        mutations = {
            "dataset digest": lambda r: r.update(dataset_sha256="0" * 64),
            "missing protocol": lambda r: r.pop("quality_protocol"),
            "wrong seed type": lambda r: r["settings"].update(seed="23"),
            "wrong seed": lambda r: r["settings"].update(seed=24),
            "schedule digest": lambda r: r["quality_protocol"].update(schedule_sha256="0" * 64),
            "ordered schedule": lambda r: r["quality_protocol"]["schedule"].reverse(),
            "same reorder in all formats": lambda r: [q["quality"]["items"].reverse() for q in r["formats"].values()],
            "cached total": lambda r: r["formats"]["FP16"]["quality"]["scores"]["all"].update(correct=72),
            "invalid prediction": lambda r: r["formats"]["FP16"]["quality"]["items"][0].update(prediction="D"),
            "cached correctness": lambda r: r["formats"]["FP16"]["quality"]["items"][0].update(correct=True),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                changed = copy.deepcopy(source)
                mutate(changed)
                with self.assertRaises(BenchError):
                    markdown(changed)
        # A valid same-fixture partial result remains reportable.
        partial = copy.deepcopy(source)
        del partial["formats"]["Q8_0"]
        self.assertIn("Partial run", markdown(partial))
        # Throughput-only runs still have the manifest but no quality rows.
        throughput_only = copy.deepcopy(source)
        for row in throughput_only["formats"].values():
            del row["quality"]
        self.assertNotIn("## Paired outcome diagnostic", markdown(throughput_only))

    def test_fixed_report_rejects_corrupted_legacy_and_manifest_evidence(self):
        source = read_measured(ROOT / "results" / "cloud-cpu-q4-pilot.json")
        self.assertIn("8/24", markdown(source))
        modern = copy.deepcopy(source)
        modern["quality_protocol"] = trial_manifest(dataset(), source["settings"]["seed"], "fixed-v1")[1]
        self.assertIn("8/24", markdown(modern))
        mutations = {
            "digest": lambda r: r.update(dataset_sha256="0" * 64),
            "reordered": lambda r: r["formats"]["Q4_K_M"]["quality"]["items"].reverse(),
            "truncated": lambda r: r["formats"]["Q4_K_M"]["quality"]["items"].pop(),
            "cached total": lambda r: r["formats"]["Q4_K_M"]["quality"]["scores"]["all"].update(correct=24),
            "invalid parsed value": lambda r: r["formats"]["Q4_K_M"]["quality"]["items"][0].update(prediction="D"),
        }
        for original in (source, modern):
            for name, mutate in mutations.items():
                with self.subTest(name=name, has_manifest="quality_protocol" in original):
                    bad = copy.deepcopy(original)
                    mutate(bad)
                    with self.assertRaises(BenchError):
                        markdown(bad)
        modern["quality_protocol"]["schedule"].reverse()
        with self.assertRaisesRegex(BenchError, "Fixed prompt manifest"):
            markdown(modern)

    def test_file_verification_rejects_modified_and_non_gguf(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "fixture.gguf"
            raw = b"GGUF\x00test only"
            p.write_bytes(raw)
            meta = {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
            self.assertEqual(verify_model(p, meta), p.resolve())
            p.write_bytes(raw[:-1] + b"!")
            with self.assertRaisesRegex(BenchError, "SHA-256"):
                verify_model(p, meta)
            p.write_bytes(b"TEXT" + raw[4:])
            with self.assertRaisesRegex(BenchError, "Not a GGUF"):
                verify_model(p, meta)

    def test_bench_separates_prefill_decode_and_rejects_mismatch(self):
        settings = config()
        source = json.loads((ROOT / "config" / "llama.cpp.json").read_text())["commit"]
        fixed = {"build_commit": source[:9], "n_threads": 2, "n_gpu_layers": 0,
                 "samples_ts": [12, 14, 15, 13, 16], "backends": "CPU",
                 "n_batch": 512, "n_ubatch": 128}
        pp = {**fixed, "n_prompt": 128, "n_gen": 0}
        tg = {**fixed, "n_prompt": 0, "n_gen": 32}
        result = metrics_from_bench(json.dumps([pp, tg]), settings, source)
        self.assertEqual(result["prefill"]["tokens_sec"], 14)
        self.assertEqual(result["decode"]["tokens_sec"], 14)
        for bogus in [{**tg, "n_threads": 9}, {**tg, "build_commit": "01234567"},
                      {**tg, "samples_ts": [2, 3]}, {**tg, "samples_ts": [1, 2, 3, 4, float("nan")]}]:
            with self.assertRaises(BenchError):
                metrics_from_bench(json.dumps([pp, bogus]), settings, source)

    def test_config_bounds_and_loopback_path(self):
        with self.assertRaises(BenchError):
            config(threads=-1)
        with self.assertRaises(BenchError):
            config(gpu_layers=999)
        with self.assertRaises(BenchError):
            request(1234, "", "https://example.invalid")

    def test_report_never_labels_smoke_as_measured(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "smoke.json"
            p.write_text('{"kind":"tooling_smoke_only"}')
            with self.assertRaises(BenchError):
                read_measured(p)
        fake = {"host": {"cpu_reported": "Fixture only", "system": "Linux", "machine": "x86_64"},
                "settings": config(), "llama_cpp": "test-only", "formats": {
                    "FP16": {"model_bytes": 0, "throughput": {"prefill": {"tokens_sec": 5},
                                                            "decode": {"tokens_sec": 3}}}}}
        self.assertIn("| FP16 |", markdown(fake))
        self.assertIn("3.00", svg(fake))


if __name__ == "__main__":
    unittest.main()
