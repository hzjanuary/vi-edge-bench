"""Explicit setup and local measurements; never downloads during a run."""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from .report import write_report
from .runner import (
    BenchError, LABELS, QUALITY_PROTOCOLS, ROOT, config, dataset, fetch_models, read_json,
    render_prompt, run, summarize, trial_manifest, summarize_counterbalanced,
)


def source_check():
    listing = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout.split("\0")
    for name in filter(None, listing):
        p = ROOT / name
        if (
            p.is_symlink() or p.stat().st_size > 1_000_000
            or p.suffix.lower() in {".gguf", ".safetensors", ".bin", ".sqlite", ".db", ".pem", ".key"}
            or ".env" in p.name or ".cache" in p.parts
        ):
            raise BenchError(f"Unexpected private, linked or large tracked file: {name}")
    print("Source-only tracked files verified.")


def main():
    p = argparse.ArgumentParser(prog="python -m viedgebench")
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke", help="Validate the fixtures and templates only; no model or network.")
    commands.add_parser("verify-source", help="Check tracked source inventory.")
    fetch = commands.add_parser("fetch", help="Explicitly fetch and verify official pinned weights.")
    fetch.add_argument("--models", type=Path, required=True)
    fetch.add_argument("--format", choices=LABELS, action="append", dest="formats")
    bench = commands.add_parser("run", help="Measure local binaries and local verified weights.")
    bench.add_argument("--models", type=Path, required=True)
    bench.add_argument("--bin-dir", type=Path, required=True)
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--config", type=Path, default=ROOT / "config" / "benchmark.json")
    bench.add_argument("--threads", type=int)
    bench.add_argument("--gpu-layers", type=int)
    bench.add_argument("--format", choices=LABELS, action="append", dest="formats")
    bench.add_argument("--stage", choices=("both", "throughput", "quality"), default="both")
    bench.add_argument("--quality-protocol", choices=QUALITY_PROTOCOLS, default="fixed-v1",
                       help="Use counterbalanced-v2 for three option placements per question.")
    report = commands.add_parser("report", help="Render an actual measured JSON result.")
    report.add_argument("measured", type=Path)
    report.add_argument("--markdown", type=Path, required=True)
    report.add_argument("--svg", type=Path)
    args = p.parse_args()
    try:
        if args.command == "smoke":
            items = dataset()
            config()
            model_metadata = read_json(ROOT / "config" / "models.json")
            if tuple(model_metadata["formats"]) != LABELS:
                raise BenchError("Unexpected model lock")
            for item in items:
                render_prompt(item)
            scored = summarize(items, [None] * len(items))
            trials, manifest = trial_manifest(items, config()["seed"], "counterbalanced-v2")
            balanced = summarize_counterbalanced(trials, [None] * len(trials))
            print(json.dumps({"counterbalanced_presentations": len(trials),
                              "counterbalanced_schedule_sha256": manifest["schedule_sha256"],
                              "counterbalanced_scoring_fixture_count": balanced["scores"]["all"]["n"],
                              "kind": "tooling_smoke_only", "questions": len(items),
                              "label_counts": Counter(i["answer"] for i in items),
                              "scoring_fixture_count": scored["scores"]["all"]["n"],
                              "model_runs": 0}))
        elif args.command == "verify-source":
            source_check()
        elif args.command == "fetch":
            fetch_models(args.models, read_json(ROOT / "config" / "models.json"), args.formats or LABELS)
        elif args.command == "run":
            run(config(args.config, threads=args.threads, gpu_layers=args.gpu_layers),
                args.models, args.bin_dir, args.output, args.formats or LABELS, args.stage,
                args.quality_protocol)
        else:
            write_report(args.measured, args.markdown, args.svg)
    except (OSError, ValueError, BenchError, subprocess.SubprocessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError):
            message = f"local command exited with code {exc.returncode}"
        elif isinstance(exc, subprocess.TimeoutExpired):
            message = "local command exceeded its timeout"
        else:
            message = str(exc)
        print(f"ViEdgeBench: {message}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
