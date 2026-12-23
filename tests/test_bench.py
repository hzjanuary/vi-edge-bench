import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from viedgebench.report import markdown, read_measured, svg
from viedgebench.runner import (
    BenchError, ROOT, choice, config, dataset, metrics_from_bench, render_prompt,
    request, summarize, verify_model,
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
