"""Render in-table comparisons and a dependency-free SVG from measured rows."""

from html import escape
from pathlib import Path

from .runner import BenchError, LABELS, read_json


def read_measured(path):
    result = read_json(path)
    if result.get("kind") != "measured" or not result.get("formats"):
        raise BenchError("Report requires measured output, not a smoke test")
    formats = result["formats"]
    if set(formats) - set(LABELS):
        raise BenchError("Unknown measurement format")
    return result


def markdown(result):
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
