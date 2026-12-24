"""Pinned, local-only benchmark runner with no third-party Python dependencies."""

import hashlib
import json
import math
import os
import platform
import re
import secrets
import socket
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from datetime import datetime, timezone
from urllib.error import URLError
from urllib.request import (
    HTTPRedirectHandler, ProxyHandler, Request, build_opener,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "vi-synthetic-v1.jsonl"
LABELS = ("FP16", "Q8_0", "Q4_K_M")
QUALITY_PROTOCOLS = ("fixed-v1", "counterbalanced-v2")
CHOICES = "ABC"
PROMPT_PREFIX = "Chọn đúng một đáp án: A, B hoặc C. Chỉ trả lời bằng một chữ cái."
BENCH_KEYS = {"threads", "gpu_layers", "prompt_tokens", "generation_tokens", "repetitions",
              "context_tokens", "max_answer_tokens", "seed", "model_verify",
              "batch_tokens", "ubatch_tokens"}


class BenchError(Exception):
    pass


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dataset(path=DATASET):
    items = []
    seen = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if (
            type(item) is not dict
            or set(item) != {"id", "category", "prompt", "options", "answer"}
            or not isinstance(item["id"], str)
            or not re.fullmatch(r"[a-z]+-[0-9]{2}", item["id"])
            or item["id"] in seen
            or item["category"] not in {"context", "language", "reasoning"}
            or not isinstance(item["prompt"], str)
            or not 1 <= len(item["prompt"]) <= 1000
            or type(item["options"]) is not list
            or len(item["options"]) != 3
            or any(type(o) is not str or not 1 <= len(o) <= 200 for o in item["options"])
            or len(set(item["options"])) != 3
            or not isinstance(item["answer"], str)
            or item["answer"] not in CHOICES
            or len(item["answer"]) != 1
            or any("<|" in x for x in [item["prompt"], *item["options"]])
        ):
            raise BenchError("Invalid or duplicate dataset item")
        seen.add(item["id"])
        items.append(item)
    if not items:
        raise BenchError("Empty dataset")
    return items


def render_prompt(item):
    choices = "\n".join(f"{label}. {value}" for label, value in zip(CHOICES, item["options"], strict=True))
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{PROMPT_PREFIX}\n{item['prompt']}\n{choices}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def choice(text):
    match = re.fullmatch(r"\s*([ABC])(?:[.)])?\s*", text, re.IGNORECASE)
    return match[1].upper() if match else None


def summarize(items, answers):
    if len(items) != len(answers):
        raise BenchError("Answer count does not match dataset")
    rows = [{**{k: item[k] for k in ("id", "category", "answer")}, "prediction": prediction,
             "correct": prediction == item["answer"]}
            for item, prediction in zip(items, answers, strict=True)]
    counts = {}
    for name in ("all", "context", "language", "reasoning"):
        group = [r for r in rows if name == "all" or r["category"] == name]
        counts[name] = {"n": len(group), "correct": sum(r["correct"] for r in group),
                        "invalid": sum(r["prediction"] is None for r in group)}
    return {"scores": counts, "items": rows}


def counterbalanced_trials(items, seed):
    """Three deterministic cyclic option orders per item, balanced independently.

    SHA-256 ranking makes ordering stable across Python versions. The initial
    permutation may differ by item; rotations give each canonical option all
    three displayed positions exactly once. Trials are globally interleaved.
    """
    def rank(token):
        return hashlib.sha256(f"v2:{seed}:{token}".encode()).digest()

    rows = []
    for item in items:
        base = sorted(CHOICES, key=lambda x: (rank(f"{item['id']}:{x}"), x))
        for shift in range(3):
            order = "".join(base[shift:] + base[:shift])
            trial = f"{item['id']}:{shift}"
            rows.append({
                **item, "trial_id": trial, "canonical_order": order,
                "canonical_answer": item["answer"],
                "options": [item["options"][CHOICES.index(c)] for c in order],
                "answer": CHOICES[order.index(item["answer"])],
            })
    return sorted(rows, key=lambda x: (rank(x["trial_id"]), x["trial_id"]))


def summarize_counterbalanced(trials, predictions):
    """Strict displayed-letter scoring and canonical semantic consistency."""
    if any(p is not None and p not in tuple(CHOICES) for p in predictions):
        raise BenchError("Counterbalanced predictions must be parsed choices or null")
    result = summarize(trials, predictions)
    by_question = {}
    for item, row in zip(trials, result["items"], strict=True):
        order = item["canonical_order"]
        if len(order) != 3 or set(order) != set(CHOICES) or order[CHOICES.index(item["answer"])] != item["canonical_answer"]:
            raise BenchError("Invalid canonical order or answer mapping")
        pred = row["prediction"]
        row.update({
            "trial_id": item["trial_id"], "canonical_order": order,
            "canonical_answer": item["canonical_answer"],
            "canonical_prediction": order[CHOICES.index(pred)] if pred is not None and pred in CHOICES else None,
        })
        by_question.setdefault(item["id"], []).append(row)

    groups = list(by_question.values())
    if any(len(group) != 3 or {r["answer"] for r in group} != set(CHOICES)
           or len({r["canonical_answer"] for r in group}) != 1
           or any({r["canonical_order"][i] for r in group} != set(CHOICES) for i in range(3))
           for group in groups):
        raise BenchError("Incomplete counterbalanced question group")

    def stats(rows):
        return {"n": len(rows), "correct": sum(r["correct"] for r in rows),
                "invalid": sum(r["prediction"] is None for r in rows)}

    return {
        **result,
        "displayed_gold_position": {c: stats([r for r in result["items"] if r["answer"] == c])
                                    for c in CHOICES},
        "displayed_prediction_counts": {**{c: sum(r["prediction"] == c for r in result["items"])
                                           for c in CHOICES},
                                       "invalid": sum(r["prediction"] is None for r in result["items"])},
        "question_level": {
            "n": len(groups),
            "all_three_correct": sum(all(r["correct"] for r in group) for group in groups),
            "all_three_valid": sum(all(r["prediction"] is not None for r in group) for group in groups),
            "canonical_consistent_valid": sum(
                all(r["canonical_prediction"] is not None for r in group)
                and len({r["canonical_prediction"] for r in group}) == 1 for group in groups),
        },
    }


def trial_manifest(items, seed, protocol):
    if protocol not in QUALITY_PROTOCOLS:
        raise BenchError("Unknown quality protocol")
    rows = counterbalanced_trials(items, seed) if protocol == "counterbalanced-v2" else items
    ordered = [{"trial_id": r.get("trial_id", r["id"]),
                "prompt_sha256": hashlib.sha256(render_prompt(r).encode()).hexdigest()}
               for r in rows]
    checksum = hashlib.sha256(json.dumps(ordered, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
    return rows, {"name": protocol, "base_questions": len(items), "presentations": len(rows),
                  "schedule_sha256": checksum, "schedule": ordered}


def model_path(directory, meta):
    name = meta["file"]
    if not re.fullmatch(r"[a-z0-9._-]+\.gguf", name):
        raise BenchError("Invalid artifact filename")
    p = Path(directory) / name
    if p.is_symlink():
        raise BenchError("Model file may not be a symlink")
    return p


def verify_model(path, meta):
    if not path.is_file() or path.stat().st_size != meta["size"]:
        raise BenchError(f"Missing or incorrect file size: {path.name}; run fetch first")
    with path.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise BenchError(f"Not a GGUF file: {path.name}")
    if digest(path) != meta["sha256"]:
        raise BenchError(f"SHA-256 mismatch: {path.name}")
    return path.resolve()


def fetch_models(directory, model_lock, labels=LABELS):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for label in labels:
        meta = model_lock["formats"][label]
        path = model_path(directory, meta)
        if path.exists():
            verify_model(path, meta)
            print(f"{label}: verified existing {path.name}", flush=True)
            continue
        url = (f"https://huggingface.co/{model_lock['repository']}/resolve/"
               f"{model_lock['revision']}/{meta['file']}?download=true")
        partial = path.with_suffix(".gguf.part")
        if partial.is_symlink():
            raise BenchError(f"Partial file may not be a symlink: {partial.name}")
        if partial.exists() and (not partial.is_file() or partial.stat().st_size > meta["size"]):
            raise BenchError(f"Invalid partial file: {partial.name}")
        if not partial.exists() or partial.stat().st_size < meta["size"]:
            subprocess.run(["curl", "--proto", "=https", "--proto-redir", "=https", "-fsSL",
                            "--continue-at", "-", "--connect-timeout", "30", "--max-time", "1800",
                            url, "-o", str(partial)], check=True, timeout=1810)
        verify_model(partial, meta)
        partial.replace(path)
        print(f"{label}: fetched and verified {path.name}", flush=True)


def config(path=ROOT / "config" / "benchmark.json", *, threads=None, gpu_layers=None):
    settings = read_json(path)
    if type(settings) is not dict or set(settings) != BENCH_KEYS:
        raise BenchError("Settings keys do not match the published config")
    if threads is not None:
        settings["threads"] = threads
    if gpu_layers is not None:
        settings["gpu_layers"] = gpu_layers
    bounds = {
        "threads": (1, 64), "gpu_layers": (0, 128), "prompt_tokens": (16, 4096),
        "generation_tokens": (8, 1024), "repetitions": (2, 20), "context_tokens": (256, 8192),
        "max_answer_tokens": (1, 64), "seed": (0, 2**31 - 1),
        "batch_tokens": (16, 4096), "ubatch_tokens": (16, 4096),
    }
    for k, (low, high) in bounds.items():
        if type(settings[k]) is not int or not low <= settings[k] <= high:
            raise BenchError(f"Out of range: {k}")
    if settings["ubatch_tokens"] > settings["batch_tokens"]:
        raise BenchError("Physical microbatch cannot exceed logical batch")
    if settings["model_verify"] is not True:
        raise BenchError("Pinned GGUF integrity verification cannot be disabled")
    return settings


def executable(bin_dir, name):
    path = Path(bin_dir) / name
    if not path.is_file() or not os.access(path, os.X_OK):
        raise BenchError(f"Missing executable: {name}")
    return path.resolve()


def clean_env():
    keep = {"PATH", "SYSTEMROOT", "WINDIR", "TMPDIR", "LD_LIBRARY_PATH",
            "DYLD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES"}
    result = {k: v for k, v in os.environ.items() if k in keep}
    return {**result, "LC_ALL": "C", "LLAMA_OFFLINE": "1", "HF_HUB_OFFLINE": "1"}


def metrics_from_bench(raw, settings, pinned):
    rows = json.loads(raw)
    if not isinstance(rows, list) or len(rows) != 2:
        raise BenchError("Expected one prefill and one decode row from llama-bench")
    result = {}
    for row in rows:
        if row.get("n_prompt") == settings["prompt_tokens"] and row.get("n_gen") == 0:
            phase = "prefill"
        elif row.get("n_gen") == settings["generation_tokens"] and row.get("n_prompt") == 0:
            phase = "decode"
        else:
            raise BenchError("Unexpected llama-bench token counts")
        version = str(row.get("build_commit", ""))
        if len(version) < 7 or not pinned.startswith(version):
            raise BenchError("llama-bench revision does not match the pin")
        if row.get("n_threads") != settings["threads"] or row.get("n_gpu_layers") != settings["gpu_layers"]:
            raise BenchError("llama-bench reported a different hardware configuration")
        if row.get("n_batch") != settings["batch_tokens"] or row.get("n_ubatch") != settings["ubatch_tokens"]:
            raise BenchError("llama-bench reported a different batch configuration")
        if settings["gpu_layers"] and not row.get("gpu_info"):
            raise BenchError("GPU layers were requested, but no GPU was reported")
        speeds = row.get("samples_ts")
        if (phase in result or not isinstance(speeds, list)
                or len(speeds) != settings["repetitions"]
                or any(type(rate) not in (float, int) or not math.isfinite(rate) or rate <= 0 for rate in speeds)):
            raise BenchError("Missing or invalid llama-bench samples")
        result[phase] = {
            "tokens_sec": round(statistics.mean(speeds), 3),
            "standard_deviation": round(statistics.stdev(speeds), 3),
            "samples_tokens_sec": speeds,
            "build_commit_reported": version,
            "backends": row.get("backends"),
            "n_batch_reported": row.get("n_batch"),
            "n_ubatch_reported": row.get("n_ubatch"),
            "n_ctx_reported": row.get("n_ctx"),
            "n_gpu_layers_reported": row.get("n_gpu_layers"),
            "n_threads_reported": row.get("n_threads"),
            "cpu_info": row.get("cpu_info"),
            "gpu_info": row.get("gpu_info"),
        }
    return result


def bench(path, binary, settings, pin):
    args = [str(binary), "--offline", "-m", str(path), "-p", str(settings["prompt_tokens"]),
            "-n", str(settings["generation_tokens"]), "-r", str(settings["repetitions"]),
            "-ngl", str(settings["gpu_layers"]), "-t", str(settings["threads"]),
            "-b", str(settings["batch_tokens"]), "-ub", str(settings["ubatch_tokens"]), "-o", "json"]
    r = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       check=True, text=True, env=clean_env(), timeout=600)
    return metrics_from_bench(r.stdout, settings, pin["commit"])


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise BenchError("Loopback server returned a redirect")


LOOPBACK = build_opener(ProxyHandler({}), NoRedirect())


def request(port, key, path, data=None, timeout=15):
    if path not in ("/health", "/completion"):
        raise BenchError("Unexpected local endpoint")
    body = None if data is None else json.dumps(data, ensure_ascii=False).encode()
    req = Request(f"http://127.0.0.1:{port}{path}", data=body, headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json",
    })
    with LOOPBACK.open(req, timeout=timeout) as reply:
        raw = reply.read(262_145)
        if len(raw) > 262_144:
            raise BenchError("Unexpectedly large local response")
        return json.loads(raw)


def peak_rss_kib(pid):
    if platform.system() != "Linux":
        return None
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except (OSError, ValueError):
        return None
    return None


def quality(path, binary, settings, items, pin, protocol="fixed-v1"):
    version = subprocess.run([str(binary), "--version"], capture_output=True, text=True,
                             check=True, timeout=15, env=clean_env())
    if pin["commit"][:7] not in version.stdout + version.stderr:
        raise BenchError("llama-server revision does not match the pin")
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    key = secrets.token_hex(24)
    args = [str(binary), "--offline", "--no-webui", "--model", str(path), "--host", "127.0.0.1", "--port", str(port),
            "--api-key", key, "--threads", str(settings["threads"]), "--n-gpu-layers",
            str(settings["gpu_layers"]), "--ctx-size", str(settings["context_tokens"]), "--parallel", "1",
            "--batch-size", str(settings["batch_tokens"]), "--ubatch-size", str(settings["ubatch_tokens"])]
    with tempfile.TemporaryFile() as diagnostics:
        proc = subprocess.Popen(args, stdout=diagnostics, stderr=diagnostics, env=clean_env())
        try:
            limit = time.monotonic() + 120
            while time.monotonic() < limit and proc.poll() is None:
                try:
                    if request(port, key, "/health", timeout=0.4).get("status") == "ok":
                        break
                except (URLError, TimeoutError, ConnectionError):
                    time.sleep(0.2)
            else:
                raise BenchError("llama-server did not become ready on loopback")
            predictions = []
            for item in items:
                res = request(port, key, "/completion", {
                    "prompt": render_prompt(item), "n_predict": settings["max_answer_tokens"],
                    "temperature": 0, "seed": settings["seed"], "cache_prompt": False,
                    "stream": False, "stop": ["<|im_end|>"],
                }, timeout=30)
                output = res.get("content")
                if not isinstance(output, str):
                    raise BenchError("Missing completion text")
                predictions.append(choice(output))
            scored = (summarize_counterbalanced(items, predictions)
                      if protocol == "counterbalanced-v2" else summarize(items, predictions))
            return {**scored, "server_peak_rss_kib": peak_rss_kib(proc.pid)}
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=8)


def host_info():
    name = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                name = line.partition(":")[2].strip()
                break
    except OSError:
        pass
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    cpus = len(affinity) if affinity is not None else os.cpu_count()
    return {"system": platform.system(), "machine": platform.machine(), "cpu_reported": name,
            "logical_cpus_visible": cpus, "cpu_affinity": affinity, "python": platform.python_version()}


def run(settings, model_dir, bin_dir, output, labels=LABELS, stage="both", protocol="fixed-v1"):
    model_lock = read_json(ROOT / "config" / "models.json")
    pin = read_json(ROOT / "config" / "llama.cpp.json")
    names = {"throughput": ("llama-bench",), "quality": ("llama-server",),
             "both": ("llama-bench", "llama-server")}
    binaries = {name: executable(bin_dir, name) for name in names[stage]}
    if protocol not in QUALITY_PROTOCOLS or len(set(labels)) != len(labels):
        raise BenchError("Invalid quality protocol or duplicate format")
    items, manifest = trial_manifest(dataset(), settings["seed"], protocol)
    result = {
        "schema_version": 2 if protocol == "counterbalanced-v2" else 1,
        "kind": "measured", "settings": settings, "stage": stage,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": host_info(), "llama_cpp": pin["commit"], "model_revision": model_lock["revision"],
        "dataset_sha256": digest(DATASET), "energy": "not measured", "formats": {},
        "quality_protocol": manifest, "requested_formats": list(labels),
    }
    for label in labels:
        print(f"{label}: verifying and measuring ({stage})", flush=True)
        meta = model_lock["formats"][label]
        path = verify_model(model_path(model_dir, meta), meta)
        measurements = {"model_bytes": meta["size"], "model_sha256": meta["sha256"]}
        if "llama-bench" in binaries:
            measurements["throughput"] = bench(path, binaries["llama-bench"], settings, pin)
        if "llama-server" in binaries:
            measurements["quality"] = quality(path, binaries["llama-server"], settings, items, pin, protocol)
        measurements["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        result["formats"][label] = measurements
        write_json(output, result)
    return result
