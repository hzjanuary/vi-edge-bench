"""Render in-table comparisons and a dependency-free SVG from measured rows."""

from collections import Counter, defaultdict
from html import escape
from itertools import combinations
from pathlib import Path

from .runner import (
    BenchError, DATASET, LABELS, dataset, digest, read_json,
    summarize, summarize_counterbalanced, trial_manifest,
)


def read_measured(path):
    result = read_json(path)
    if result.get("kind") != "measured" or not result.get("formats"):
        raise BenchError("Report requires measured output, not a smoke test")
    formats = result["formats"]
    if set(formats) - set(LABELS):
        raise BenchError("Unknown measurement format")
    return result


def validate_fixed_quality(result):
    """Audit both legacy fixed-v1 artifacts and newly recorded fixed manifests."""
    protocol = result.get("quality_protocol", {})
    if not isinstance(protocol, dict):
        raise BenchError("Invalid quality protocol metadata")
    if protocol.get("name") == "counterbalanced-v2" or result.get("schema_version") == 2:
        return
    if protocol and protocol.get("name") != "fixed-v1":
        raise BenchError("Unknown quality protocol")
    if protocol or any(row.get("quality") is not None for row in result["formats"].values()):
        if result.get("dataset_sha256") != digest(DATASET):
            raise BenchError("Fixed dataset SHA-256 differs from bundled fixture")
        items = dataset()
        if protocol:
            try:
                mode_seed = result["settings"]["seed"]
                if type(mode_seed) is not int or not 0 <= mode_seed < 2**31:
                    raise BenchError("Invalid fixed seed")
                _, expected = trial_manifest(items, mode_seed, "fixed-v1")
            except (KeyError, TypeError, ValueError) as exc:
                raise BenchError("Invalid fixed seed or fixture") from exc
            if protocol != expected:
                raise BenchError("Fixed prompt manifest differs from bundled fixture")
        for label, format_row in result["formats"].items():
            quality = format_row.get("quality")
            if quality is None:
                continue
            try:
                predictions = [row["prediction"] for row in quality["items"]]
                if any(p is not None and p not in ("A", "B", "C") for p in predictions):
                    raise BenchError("Fixed predictions must be parsed choices or null")
                rescored = summarize(items, predictions)
            except (KeyError, TypeError, ValueError) as exc:
                raise BenchError(f"Invalid fixed rows for {label}") from exc
            if any(quality.get(key) != value for key, value in rescored.items()):
                raise BenchError(f"Fixed trial rows or aggregate scores disagree for {label}")


def paired_diagnostics(result):
    """Compare matched screening outcomes; the question is the unit of analysis."""
    protocol = result.get("quality_protocol", {})
    if not isinstance(protocol, dict):
        raise BenchError("Invalid quality protocol metadata")
    if protocol.get("name") != "counterbalanced-v2":
        if result.get("schema_version") == 2:
            raise BenchError("Missing counterbalanced-v2 protocol metadata")
        return []
    # v2 uses the bundled fixture and its deterministic seed-based manifest.
    # Agreement between format rows alone is insufficient: every format could
    # carry the same wrong order, answer mapping, or cached aggregate.
    if result.get("dataset_sha256") != digest(DATASET):
        raise BenchError("Counterbalanced dataset SHA-256 differs from bundled fixture")
    try:
        seed = result["settings"]["seed"]
        if type(seed) is not int or not 0 <= seed < 2**31:
            raise BenchError("Invalid counterbalanced seed")
        trials, expected_manifest = trial_manifest(dataset(), seed, "counterbalanced-v2")
    except (KeyError, TypeError, ValueError) as exc:
        raise BenchError("Invalid counterbalanced seed or fixture") from exc
    if protocol != expected_manifest:
        raise BenchError("Counterbalanced prompt manifest differs from bundled fixture")
    by_format = {}
    for label in LABELS:
        quality = result["formats"].get(label, {}).get("quality")
        if quality is None:
            continue
        try:
            items = quality["items"]
            if len(items) != len(trials):
                raise BenchError("Incomplete counterbalanced trials")
            rescored = summarize_counterbalanced(trials, [row["prediction"] for row in items])
        except (KeyError, TypeError, ValueError) as exc:
            raise BenchError(f"Invalid counterbalanced rows for {label}") from exc
        if rescored["items"] != items:
            raise BenchError(f"Counterbalanced paired trial manifests differ or row scores disagree for {label}")
        if any(quality.get(key) != value for key, value in rescored.items()):
            raise BenchError(f"Counterbalanced aggregate scores disagree for {label}")
        by_format[label] = items
    comparisons = []
    for left, right in combinations(by_format, 2):
        placements = Counter()
        invalid = Counter()
        question_scores = defaultdict(lambda: [0, 0])
        for a, b in zip(by_format[left], by_format[right]):
            ac = a["prediction"] == a["answer"]
            bc = b["prediction"] == b["answer"]
            placements[(ac, bc)] += 1
            invalid[(a["prediction"] is None, b["prediction"] is None)] += 1
            question_scores[a["id"]][0] += ac
            question_scores[a["id"]][1] += bc
        questions = Counter((a > b) - (a < b) for a, b in question_scores.values())
        comparisons.append({
            "left": left, "right": right,
            "both_correct": placements[(True, True)],
            "left_only_correct": placements[(True, False)],
            "right_only_correct": placements[(False, True)],
            "neither_correct": placements[(False, False)],
            "left_more_questions": questions[1],
            "right_more_questions": questions[-1],
            "tied_questions": questions[0],
            "both_invalid": invalid[(True, True)],
            "left_only_invalid": invalid[(True, False)],
            "right_only_invalid": invalid[(False, True)],
        })
    return comparisons


def markdown(result):
    validate_fixed_quality(result)
    paired = paired_diagnostics(result)
    info = result["host"]
    setup = result["settings"]
    lines = [
        "# Measured results",
        "",
        f"Reported device: {info['cpu_reported']} ({info['system']} {info['machine']}); "
        f"{setup['threads']} threads, {setup['gpu_layers']} GPU layers requested.",
        "",
        f"llama.cpp commit: `{result['llama_cpp']}`. "
        "Model weights and the benchmark dataset are pinned in the run metadata.",
        "",
        "| Format | GGUF MiB | Prefill tok/s | Decode tok/s | Server peak RSS MiB | Exact choices | Invalid outputs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label in LABELS:
        a = result["formats"].get(label)
        if a is None:
            continue
        throughput = a.get("throughput")
        quality = a.get("quality")
        prefill = f"{throughput['prefill']['tokens_sec']:.2f}" if throughput else "—"
        decode = f"{throughput['decode']['tokens_sec']:.2f}" if throughput else "—"
        rss = (
            f"{quality['server_peak_rss_kib'] / 1024:.2f}"
            if quality and quality["server_peak_rss_kib"] is not None else "—"
        )
        exact = f"{quality['scores']['all']['correct']}/{quality['scores']['all']['n']}" if quality else "—"
        invalid = str(quality["scores"]["all"]["invalid"]) if quality else "—"
        lines.append(f"| {label} | {a['model_bytes'] / 2**20:.2f} | {prefill} | {decode} | {rss} | {exact} | {invalid} |")
    lines += [
        "",
        f"Throughput uses llama-bench pp{setup['prompt_tokens']} and tg{setup['generation_tokens']} "
        f"with {setup['repetitions']} samples per phase. RSS is Linux VmHWM of llama-server during "
        "the synthetic quality run, not machine RAM or GPU VRAM. Energy was not measured.",
        "",
        "The quality figures describe an original synthetic fixed-choice screening fixture only; "
        "they are not a population estimate for Vietnamese quality. See the full JSON for "
        "per-item predictions, throughput repetitions and hardware metadata.",
        "",
    ]
    protocol = result.get("quality_protocol", {})
    if protocol.get("name") == "counterbalanced-v2":
        lines += [
            "## Counterbalanced option-position diagnostic",
            "",
            f"{protocol['base_questions']} unique questions, {protocol['presentations']} presentations; "
            f"same ordered prompt hash for all formats: `{protocol['schedule_sha256']}`.",
            "",
            "| Format | Gold A correct | Gold B correct | Gold C correct | All three correct (questions) | Valid and semantically consistent (questions) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for label in LABELS:
            quality = result["formats"].get(label, {}).get("quality")
            if quality is None:
                continue
            positions = quality["displayed_gold_position"]
            fractions = [f"{positions[c]['correct']}/{positions[c]['n']}" for c in "ABC"]
            q = quality["question_level"]
            lines.append(f"| {label} | {' | '.join(fractions)} | {q['all_three_correct']}/{q['n']} | {q['canonical_consistent_valid']}/{q['n']} |")
        lines += [
            "",
            "Each question contributes three cyclic answer placements, not three independent questions. "
            "An always-one-letter predictor scores exactly one placement per question (33.3%) "
            "but has zero all-three-correct and zero canonical-consistent-valid questions. "
            "Consistency alone does not establish correctness. No population inference.",
            "",
        ]
    if paired:
        lines += [
            "## Paired outcome diagnostic",
            "",
            "| Left / right | Both correct | Left only correct | Right only correct | Neither correct | Questions left > right | Questions right > left | Questions tied |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in paired:
            lines.append(
                f"| {row['left']} / {row['right']} | {row['both_correct']} | "
                f"{row['left_only_correct']} | {row['right_only_correct']} | "
                f"{row['neither_correct']} | {row['left_more_questions']} | "
                f"{row['right_more_questions']} | {row['tied_questions']} |"
            )
        lines += [
            "",
            "| Left / right | Both invalid | Left only invalid | Right only invalid |",
            "| --- | ---: | ---: | ---: |",
        ]
        for row in paired:
            lines.append(
                f"| {row['left']} / {row['right']} | {row['both_invalid']} | "
                f"{row['left_only_invalid']} | {row['right_only_invalid']} |"
            )
        lines += [
            "",
            "Placement outcomes are matched by trial; question comparisons sum strict correct "
            "placements within each question (0–3), with invalid answers counted wrong. "
            "Equal totals can hide different errors. Invalid-output counts are shown separately "
            "without excluding invalid trials from accuracy. These are descriptive paired counts "
            "on a disclosed, non-random screening fixture, not independent trials, confidence "
            "intervals, significance tests or evidence of equivalence.",
            "",
        ]
    requested = result.get("requested_formats")
    if requested and set(requested) != set(result["formats"]):
        lines += ["**Partial run:** only completed formats are shown; no controlled complete-set claim.", ""]
    return "\n".join(lines)


def svg(result):
    rows = [(label, result["formats"][label]["throughput"]["decode"]["tokens_sec"])
            for label in LABELS if label in result["formats"] and "throughput" in result["formats"][label]]
    if not rows:
        return None
    width = 690
    height = 80 + 64 * len(rows)
    max_rate = max(a for _, a in rows)
    bars = []
    for i, (name, rate) in enumerate(rows):
        y = 55 + i * 62
        bar = round(420 * rate / max_rate, 2)
        bars += [
            f'<text x="26" y="{y + 20}">{escape(name)}</text>',
            f'<rect x="125" y="{y}" width="{bar}" height="28" rx="4" fill="#2563eb"/>',
            f'<text x="{135 + bar}" y="{y + 20}">{rate:.2f}</text>',
        ]
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title">',
        '<title id="title">Measured decode throughput in tokens per second</title>',
        f'<rect width="{width}" height="{height}" rx="12" fill="#eff6ff"/>',
        '<g fill="#172554" font-family="system-ui,sans-serif" font-size="16">',
        '<text x="26" y="33" font-size="22" font-weight="700">Decode throughput · tokens/s</text>',
        *bars, '</g>', '</svg>', "",
    ])


def write_report(source, to_md, to_svg=None):
    measured = read_measured(source)
    Path(to_md).write_text(markdown(measured), encoding="utf-8")
    if to_svg:
        chart = svg(measured)
        if chart is None:
            raise BenchError("No measured throughput to chart")
        Path(to_svg).write_text(chart, encoding="utf-8")
