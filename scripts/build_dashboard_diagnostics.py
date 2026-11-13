#!/usr/bin/env python3
"""Build dashboard/diagnostics-data.js and diagnostics-index.js (Part 5 · Diagnostics).

Trial selection comes from results/plot_data/trial_level/current_performance_trials.json
(latest cohort, analysis-eligible, performance role) so the page uses exactly the
trials the rest of the dashboard uses. Each trial is joined to its raw record in
results/raw/ (SHA-256 checked) for the nvidia-smi / torch / NCCL telemetry that the
processed export does not carry: power, temperature, SM clock, step-time spread,
allocator memory and the NCCL all-reduce probe.

No time series exist in the raw records; every value is a per-trial summary over the
measured region (nvidia-smi sampled at ~0.1 s).

Usage:  python3 scripts/build_dashboard_diagnostics.py [--check]
"""

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRIALS = ROOT / "results/plot_data/trial_level/current_performance_trials.json"
RAW = ROOT / "results/raw"
CATALOG = ROOT / "dashboard/experiments-data.json"
OUT = ROOT / "dashboard/diagnostics-data.js"
INDEX = ROOT / "dashboard/diagnostics-index.js"  # small: loaded by every page for cross-links
STUDIES = ROOT / "dashboard/studies-data.json"
PARAMS_M = {
    "DistilBERT": 66,
    "GPT-2 Small": 124,
    "GPT-2 Medium": 355,
    "GPT-2 Large": 774,
    "TinyLlama-1.1B": 1100,
    "Qwen2.5-7B": 7600,
    "Qwen2.5-7B (long ctx)": 7600,
}

# Health checks: single source of truth for the diagnostics page and every cross-link.
# Each check returns one state per condition: "pass", "fail", "unknown" (a required measurement
# is missing, or one trial cannot show agreement) or "na" (the check does not apply).
CHECKS = [
    {
        "id": "telemetry",
        "t": "Telemetry complete",
        "d": "Enough nvidia-smi samples, with scope recorded",
        "label": "telemetry",
    },
    {"id": "cv", "t": "Trials agree", "d": "Throughput CV across \u2265 2 trials \u2264 3%", "label": "trial spread"},
    {"id": "jitter", "t": "Steady step times", "d": "Training step p95 \u2264 1.1 \u00d7 p50", "label": "step jitter"},
    {
        "id": "idle",
        "t": "GPUs kept busy",
        "d": "Training utilization (mean across GPUs) \u2265 60%",
        "label": "low util",
    },
    {
        "id": "mem",
        "t": "Training memory headroom",
        "d": "Peak memory on the busiest GPU < 90% of capacity",
        "label": "memory",
    },
    {
        "id": "power",
        "t": "Average power below limit",
        "d": "Peak of node power \u00f7 GPU count < 95% of nominal; single boards are not recorded and may run higher",
        "label": "avg power high",
    },
    {"id": "hot", "t": "Thermals in range", "d": "Hottest GPU < 80 \u00b0C", "label": "hot"},
    {
        "id": "clock",
        "t": "Clocks hold under load",
        "d": "Mean SM clock \u2265 85% of platform max when utilization > 80%",
        "label": "low clock",
    },
]


def check_states(c, max_clock):
    def known(*ks):
        return all(c.get(k) is not None for k in ks)

    training = c["mode"] == "training"

    def st(applies, measurable, bad):
        if not applies:
            return "na"
        if not measurable:
            return "unknown"
        return "fail" if bad() else "pass"

    return {
        "telemetry": "pass" if c["telemetry"] == "sufficient" else "fail",
        "cv": st(True, c["n"] >= 2 and known("cv"), lambda: c["cv"] > 3),
        "jitter": st(
            training, known("stepP50", "stepP95") and c["stepP50"] > 0, lambda: c["stepP95"] / c["stepP50"] > 1.1
        ),
        "idle": st(training, known("util"), lambda: c["util"] < 60),
        "mem": st(training, known("mem", "cap"), lambda: c["mem"] / c["cap"] >= 0.9),
        "power": st(True, known("pwrPeak"), lambda: c["pwrPeak"] / PLATFORM[c["platform"]]["nominalW"] >= 0.95),
        "hot": st(True, known("temp"), lambda: c["temp"] >= 80),
        "clock": st(
            not known("util") or c["util"] > 80,
            known("util", "clock"),
            lambda: c["clock"] / max_clock[c["platform"]] < 0.85,
        ),
    }


# Nominal board power from vendor spec sheets; not recorded by the runs.
PLATFORM = {
    "h100": {"label": "H100 SXM", "nominalW": 700, "interconnect": "NVLink"},
    "l40s": {"label": "L40S", "nominalW": 350, "interconnect": "PCIe"},
}
MODEL_LABEL = {
    "distilbert": "DistilBERT",
    "gpt2_small": "GPT-2 Small",
    "gpt2_medium": "GPT-2 Medium",
    "gpt2_large": "GPT-2 Large",
    "tinyllama": "TinyLlama-1.1B",
    "qwen2_5_7b": "Qwen2.5-7B",
    "qwen2_5_7b_bf16_serving": "Qwen2.5-7B",
    "qwen2_5_7b_training": "Qwen2.5-7B",
    "qwen2_5_7b_long_context": "Qwen2.5-7B (long ctx)",
}


def num(v):
    return None if v is None or isinstance(v, bool) else (float(v) if isinstance(v, int | float) else None)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 4) if xs else None


def trial_record(row):
    path = RAW / row["source_record"]
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != row["source_sha256"]:
        raise SystemExit(f"checksum mismatch: {path}")
    raw = json.loads(blob)
    m, env = raw.get("metrics", {}), raw.get("environment", {})

    def g(k):
        return num(m.get(k))

    scoped = m.get("nvidia_smi.power_metric_scope") == "sum_visible_gpus"
    ngpu = g("nvidia_smi.profiled_gpu_count") or row["gpus"]
    power = g("nvidia_smi.power_draw_watts_measured_region")
    peak = g("nvidia_smi.power_draw_max_watts_measured_region")
    return {
        "run": row["run_id"],
        "rep": row["repetition"],
        "tps": num(row["throughput_tokens_sec"]),
        "util": num(row["gpu_utilization_pct"]),
        "utilMax": g("nvidia_smi.gpu_utilization_max_measured_region"),
        "pwr": round(power / ngpu, 1) if scoped and power else None,
        "pwrPeak": round(peak / ngpu, 1) if scoped and peak else None,
        "pwrNode": round(power, 1) if scoped and power else None,
        "mem": num(row["peak_memory_gib"]),
        "cap": num(env.get("observed_gpu_memory_gb")),
        "alloc": g("torch_memory.memory_used_gb") or g("memory_worker_peak_allocated_gb"),
        "reserved": g("torch_memory.memory_reserved_gb") or g("memory_worker_peak_reserved_gb"),
        "weights": g("memory_model_weights_gb"),
        "temp": g("nvidia_smi.temperature_max_c_measured_region"),
        "clock": g("nvidia_smi.sm_clock_mean_mhz_measured_region"),
        "stepP50": g("step_time_p50_ms"),
        "stepP95": g("step_time_p95_ms"),
        "nccl": g("nccl_bandwidth_gbps"),
        "dataLoad": g("data_loading_seconds"),
        "seconds": num(row["measured_seconds"]),
        "energy": num(row["energy_j_measured_region"]),
        "jTok": num(row["joules_per_output_token"]) or num(row["joules_per_processed_token"]),
        "samples": g("nvidia_smi.measurement_samples"),
        "gap": g("nvidia_smi.measurement_max_gap_seconds"),
        "telemetry": row["telemetry_status"] or ("legacy" if not scoped else None),
        "scoped": scoped,
    }


def compact(obj):
    """Drop nulls and round to 4 significant figures to keep the page light."""
    if isinstance(obj, dict):
        return {k: compact(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [compact(v) for v in obj]
    if isinstance(obj, float):
        return float(f"{obj:.4g}")
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the diagnostics data files are stale")
    args = parser.parse_args()
    rows = [
        r
        for r in json.loads(TRIALS.read_text())
        if r["analysis_eligible"] and r["role"] == "performance" and r["selected_current_cohort"]
    ]
    catalog = json.loads(CATALOG.read_text())["experiments"]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["experiment_id"], r["platform"])].append(r)

    conditions = []
    for (eid, plat), rs in sorted(groups.items()):
        r0, cat = rs[0], catalog.get(eid, {})
        trials = [trial_record(r) for r in sorted(rs, key=lambda r: r["repetition"] or 0)]
        tps = [t["tps"] for t in trials if t["tps"]]
        agg = {
            k: mean([t[k] for t in trials])
            for k in (
                "tps",
                "util",
                "utilMax",
                "pwr",
                "pwrPeak",
                "pwrNode",
                "mem",
                "cap",
                "alloc",
                "reserved",
                "weights",
                "temp",
                "clock",
                "stepP50",
                "stepP95",
                "nccl",
                "dataLoad",
                "seconds",
                "energy",
                "jTok",
                "samples",
                "gap",
            )
        }
        agg["pwrPeak"] = max([t["pwrPeak"] for t in trials if t["pwrPeak"]], default=None)
        agg["temp"] = max([t["temp"] for t in trials if t["temp"]], default=None)
        agg["mem"] = max([t["mem"] for t in trials if t["mem"]], default=None)
        agg["cv"] = round(100 * statistics.stdev(tps) / statistics.fmean(tps), 2) if len(tps) > 1 else None
        statuses = {t["telemetry"] for t in trials}
        conditions.append(
            {
                "id": eid,
                "platform": plat,
                "mode": r0["mode"],
                "model": MODEL_LABEL.get(r0["workload"], r0["workload"]),
                "theme": cat.get("theme_label") or cat.get("phase") or "",
                "phase": cat.get("phase") or "",
                "gpus": r0["gpus"],
                "strategy": r0["strategy_detail"] or r0["strategy"],
                "precision": r0["precision"],
                "layout": r0["serving_layout"],
                "concurrency": r0["concurrency"],
                "batch": r0["per_gpu_batch_size"],
                "seq": r0["sequence_length"],
                "accum": r0["gradient_accumulation_steps"],
                "n": len(trials),
                "telemetry": "sufficient"
                if statuses == {"sufficient"}
                else "legacy"
                if "legacy" in statuses
                else "insufficient_samples"
                if "insufficient_samples" in statuses
                else "none",
                **agg,
                "trials": [{k: v for k, v in t.items() if k not in ("cap", "scoped")} for t in trials],
            }
        )

    max_clock = defaultdict(float)
    for c in conditions:
        if c.get("clock"):
            max_clock[c["platform"]] = max(max_clock[c["platform"]], c["clock"])
    for c in conditions:
        states = check_states(c, max_clock)
        c["checks"] = "".join({"pass": "P", "fail": "F", "unknown": "U", "na": "N"}[states[k["id"]]] for k in CHECKS)
        c["flags"] = [k for k, v in states.items() if v == "fail"]
        c["unknown"] = [k for k, v in states.items() if v == "unknown"]
        c["params"] = PARAMS_M.get(c["model"])

    studies = json.loads(STUDIES.read_text())["studies"]
    by_eid = defaultdict(list)
    for st in studies:
        for eid in st["ids"]:
            by_eid[eid].append(st["id"])

    index = {
        "checks": CHECKS,
        "studyTitles": {st["id"]: st["title"] for st in studies},
        "studiesByExp": by_eid,
        # key -> [flag ids]; every measured condition appears, so "has diagnostics" is a lookup.
        "flags": {f"{c['id']}@{c['platform']}": c["flags"] for c in conditions},
        # checks that could not be assessed (missing measurement / single trial)
        "unknown": {f"{c['id']}@{c['platform']}": c["unknown"] for c in conditions if c["unknown"]},
    }
    index_text = (
        "/* Generated by scripts/build_dashboard_diagnostics.py. Do not edit by hand. */\n"
        f"const DIAG_INDEX = {json.dumps(index, separators=(',', ':'), ensure_ascii=False)};\n"
        'if (typeof module !== "undefined") module.exports = DIAG_INDEX;\n'
    )

    out = {
        "maxClock": max_clock,
        "generatedFrom": [str(TRIALS.relative_to(ROOT)), "results/raw/<platform>/<E-id>/*.json"],
        "evidenceDate": max(r["completed_at"] for r in rows),
        "platforms": PLATFORM,
        "conditions": conditions,
    }
    data_text = (
        "/* Generated by scripts/build_dashboard_diagnostics.py. Do not edit by hand. */\n"
        f"const DIAG_DATA = {json.dumps(compact(out), separators=(',', ':'), ensure_ascii=False)};\n"
        'if (typeof module !== "undefined") module.exports = DIAG_DATA;\n'
    )
    emit({OUT: data_text, INDEX: index_text}, args.check)
    n_trials = sum(c["n"] for c in conditions)
    print(
        f"{OUT.relative_to(ROOT)}: {len(conditions)} conditions, {n_trials} trials"
        + (" (checked)" if args.check else "")
    )


def emit(outputs: dict, check: bool) -> None:
    """Write generated files, or with --check fail if any committed copy is stale."""
    if check:
        stale = [
            str(p.relative_to(ROOT))
            for p, text in outputs.items()
            if not p.exists() or p.read_text(encoding="utf-8") != text
        ]
        if stale:
            raise SystemExit("Stale dashboard data: " + ", ".join(stale))
        return
    for p, text in outputs.items():
        p.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
