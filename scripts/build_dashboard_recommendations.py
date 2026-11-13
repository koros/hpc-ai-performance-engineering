#!/usr/bin/env python3
"""Build dashboard/recommendations-data.js (Part 4 · Recommendations) from the studies export.

Instead of hand-curated rules, every contrast row and every serving-layout row is indexed with its context
(platform, workload, parameter count, GPU count), so the page can rank levers by
how close the measured evidence is to the reader's workload.

No numbers are written by hand here: the only curated text is a one-line
description of each lever family and how to apply it.

Usage:  python3 scripts/build_dashboard_recommendations.py [--check]
"""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dashboard" / "studies-data.json"
OUT = ROOT / "dashboard" / "recommendations-data.js"

# Parameter counts in millions (public model cards).
PARAMS = {"DistilBERT": 66, "GPT-2 Small": 124, "TinyLlama-1.1B": 1100, "Qwen2.5-7B": 7600}

# Lever families: which study tables feed them and what the reader should do with them.
FAMILIES = {
    "s1-accumulation": {
        "family": "Gradient accumulation",
        "how": "Keep the micro-batch fixed and accumulate gradients over several micro-batches before each all-reduce.",
        "watch": (
            "Changes the effective global batch: re-tune the learning rate and judge time-to-quality, not "
            "throughput alone."
        ),
    },
    "s4-ddp": {
        "family": "DDP communication settings",
        "how": "Change DDP bucket size, gradient compression or static-graph options; model and batch stay the same.",
        "watch": "Compression changes gradient numerics; check the loss curve.",
    },
    "s5-stacks": {
        "family": "Training stack (DDP vs FSDP)",
        "how": "Swap DDP for an FSDP sharding strategy and wrapping policy at the same precision and batch.",
        "watch": "Wrapping policy matters as much as the strategy; measure peak memory per GPU alongside throughput.",
    },
    "s6-topology": {
        "family": "GPU placement, P2P and NCCL",
        "how": "Pin the job to specific GPUs or change NCCL peer-to-peer and algorithm settings.",
        "watch": (
            "Results are specific to this node's PCIe/socket layout; inspect your own topology (nvidia-smi topo "
            "-m) first."
        ),
    },
    "s8-precision": {
        "family": "Numeric precision",
        "how": "Change the training precision (FP32, BF16 autocast, Transformer Engine BF16/FP8).",
        "watch": "Lower precision can change convergence; compare validation loss, not only tokens/s.",
    },
}

# S6 has two tables (original deep dive, and a matched-control recovery set) that
# name the same settings differently. Normalise names, prefer the recovery set.
ALIASES = {"default DDP": "default (unpinned)", "allreduce:Ring": "NCCL Ring", "allreduce:Tree": "NCCL Tree"}
PREFERRED_TABLE = {"s6-topology": "Recovery set"}

# S7 (real text) has no contrast table in the studies export; its contrasts come from the same
# pipeline export the other studies' contrast tables use (all_controlled_effects.csv, lever text_batching).
EFFECTS = ROOT / "results/plot_data/training_parameter_effects/all_controlled_effects.csv"
REAL_TEXT = ROOT / "results/report_data/l40s_real_text_batching.csv"
PERF = ROOT / "results/plot_data/trial_level/performance_condition_summary.csv"
TEXT_MODE = {
    "pad_to_max": "pad to max",
    "dynamic_pad": "dynamic padding",
    "length_bucketed": "length-bucketed padding",
    "pack": "packing",
}
WORKLOAD = {"gpt2_small": "GPT-2 Small", "tinyllama": "TinyLlama-1.1B"}
REAL_TEXT_FAMILY = {
    "family": "Real-text batching",
    "how": (
        "On variable-length text, pad each batch only to its longest sequence, or pack sequences into full "
        "windows, instead of padding every sequence to the maximum length."
    ),
    "watch": (
        "Packing lets attention cross document boundaries unless you mask per document; length-bucketing can "
        "leave GPUs waiting on the slowest rank."
    ),
    "appliesTo": "your training data is variable-length text that is currently padded to a fixed maximum length",
    "metric": "useful (non-padding) tokens per second",
}

LAYOUT_STUDIES = {"tinyllama-layouts": "TinyLlama-1.1B", "qwen-layouts": "Qwen2.5-7B"}


def layout_gpus(layout):
    # "TP1 × 4 replicas", "TP4, single engine"
    tp = int(layout.split("TP")[1].split()[0].rstrip(","))
    reps = int(layout.split("× ")[1].split()[0]) if "×" in layout else 1
    return tp, reps


def shape_parts(shape):
    # "prompt 1,280 · 8 concurrent"
    left, right = shape.split("·")
    return int(left.replace("prompt", "").replace(",", "").strip()), int(right.replace("concurrent", "").strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if dashboard/recommendations-data.js is stale")
    args = parser.parse_args()
    src = json.loads(SRC.read_text())
    studies = {s["id"]: s for s in src["studies"]}
    out = {
        "source": str(SRC.relative_to(ROOT)) if SRC.is_relative_to(ROOT) else str(SRC),
        "evidenceDate": src["meta"]["evidence_latest_completed_at"],
        "generatedAt": src["meta"]["generated_at"],
        "params": PARAMS,
        "studies": {},
        "contrasts": [],
        "layouts": [],
        "lowbit": [],
    }

    for sid, fam in FAMILIES.items():
        st = studies[sid]
        out["studies"][sid] = {"title": st["title"], "caveats": st["caveats"], **fam}
        for t in st["tables"]:
            keys = {c["key"] for c in t["columns"]}
            if not {"change", "verdict"} <= keys:
                continue
            for r in t["rows"]:
                if r.get("verdict") == "control" or r.get("change") is None:
                    continue
                treatment = r.get("treatment") or r.get("setting")
                control = r["control"]
                if sid == "s6-topology":
                    treatment, control = ALIASES.get(treatment, treatment), ALIASES.get(control, control)
                if treatment == control:
                    continue
                mem = None
                if r.get("control_mem") and r.get("treatment_mem"):
                    mem = round(100 * (r["treatment_mem"] / r["control_mem"] - 1), 1)
                out["contrasts"].append(
                    {
                        "study": sid,
                        "lever": f"{sid}|{control}|{treatment}",
                        "control": control,
                        "treatment": treatment,
                        "platform": (r.get("platform") or "L40S").lower(),
                        "workload": r["workload"],
                        "params": PARAMS[r["workload"]],
                        "gpus": r["gpus"],
                        "shape": r.get("shape"),
                        "change": r["change"],
                        "lo": r["lo"],
                        "hi": r["hi"],
                        "verdict": r["verdict"],
                        "memChange": mem,
                        "ids": r["ids"],
                        "table": t["title"],
                    }
                )

    # Drop duplicate contrasts (same lever and context) in favour of the preferred table.
    seen = {}
    for c in out["contrasts"]:
        k = (c["lever"], c["platform"], c["workload"], c["gpus"])
        pref = PREFERRED_TABLE.get(c["study"], "")
        if k not in seen or (pref and c["table"].startswith(pref)):
            seen[k] = c
    out["contrasts"] = list(seen.values())

    # ---- S7: real-text batching contrasts (control: pad to max) + condition rows for Part 2
    st = studies["s7-real-text"]
    out["studies"]["s7-real-text"] = {"title": st["title"], "caveats": st["caveats"], **REAL_TEXT_FAMILY}
    conds = {r["experiment_id"]: r for r in csv.DictReader(REAL_TEXT.open())}
    # condition intervals refreshed from the cohort-aware trial summary, as the published study generator does
    perf = {
        r["experiment_id"]: r
        for r in csv.DictReader(PERF.open())
        if r["platform"] == "l40s" and r["selected_current_cohort"] == "true" and r["analysis_eligible"] == "true"
    }
    for e in csv.DictReader(EFFECTS.open()):
        if e["lever"] != "text_batching":
            continue
        ctl, trt = (TEXT_MODE[e[k].split(":", 1)[1]] for k in ("control_setting", "treatment_setting"))
        cid, tid = e["control_experiment_id"], e["treatment_experiment_id"]
        out["contrasts"].append(
            {
                "study": "s7-real-text",
                "lever": f"s7-real-text|{ctl}|{trt}",
                "control": ctl,
                "treatment": trt,
                "platform": e["platform_id"],
                "workload": WORKLOAD[e["workload"]],
                "params": PARAMS[WORKLOAD[e["workload"]]],
                "gpus": int(e["gpus"]),
                "shape": None,
                "change": round(float(e["throughput_change_pct"]), 2),
                "lo": round(float(e["change_ci95_low"]), 2),
                "hi": round(float(e["change_ci95_high"]), 2),
                "verdict": e["verdict"],
                "memChange": None,
                "ids": f"{cid} → {tid}",
                "table": "all_controlled_effects.csv (text_batching)",
                "padControl": round(float(conds[cid]["padding_fraction"]), 3),
                "padTreatment": round(float(conds[tid]["padding_fraction"]), 3),
                "imbalance": round(float(conds[tid]["rank_token_imbalance"]), 3),
            }
        )
    out["realText"] = [
        {
            "id": r["experiment_id"],
            "workload": WORKLOAD[r["workload"]],
            "gpus": int(r["gpus"]),
            "mode": TEXT_MODE[r["input_contract"].split(":", 1)[1]],
            "platform": "l40s",
            "tps": round(float(r["mean_throughput_tokens_sec"]), 1),
            "lo": round(float(perf[r["experiment_id"]]["throughput_tokens_sec_ci95_low"]), 1),
            "hi": round(float(perf[r["experiment_id"]]["throughput_tokens_sec_ci95_high"]), 1),
            "n": int(perf[r["experiment_id"]]["trial_count"]),
            "pad": round(float(r["padding_fraction"]), 3),
            "imb": round(float(r["rank_token_imbalance"]), 3),
            "syn": round(float(r["synthetic_same_shape_tokens_sec"]), 1),  # same shape, synthetic fixed-length input
        }
        for r in conds.values()
    ]

    for sid, model in LAYOUT_STUDIES.items():
        st = studies[sid]
        out["studies"][sid] = {
            "title": st["title"],
            "caveats": st["caveats"],
            "family": "Serving layout",
            "how": (
                "Split the node's GPUs into tensor-parallel groups (TP) and run one engine replica per group behind a "
                "load balancer."
            ),
            "watch": (
                "Replicas only help when the model fits in one TP group's memory; check p95 latency at your real load."
            ),
        }
        for t in st["tables"]:
            for r in t["rows"]:
                tp, reps = layout_gpus(r["layout"])
                prompt, conc = shape_parts(r["shape"])
                out["layouts"].append(
                    {
                        "study": sid,
                        "model": model,
                        "params": PARAMS[model],
                        "platform": r["platform"].lower(),
                        "gpus": tp * reps,
                        "tp": tp,
                        "replicas": reps,
                        "layout": r["layout"],
                        "prompt": prompt,
                        "concurrency": conc,
                        "tps": r["tps"],
                        "ttft": r["ttft"],
                        "tpot": r["tpot"],
                        "lat": r["lat"],
                        "j": r["j"],
                        "id": r["id"],
                    }
                )

    st = studies["core-lowbit"]
    out["studies"]["core-lowbit"] = {
        "title": st["title"],
        "caveats": st["caveats"],
        "family": "Weight quantization",
        "how": "Serve a 4-bit quantized checkpoint (AWQ, GPTQ or bitsandbytes NF4) instead of BF16 weights.",
        "watch": "Quality loss is task-dependent; perplexity on a reference corpus is only a first check.",
    }
    for t in st["tables"]:
        for r in t["rows"]:
            out["lowbit"].append(
                {
                    "method": r["method"],
                    "model": "Qwen2.5-7B",
                    "params": PARAMS["Qwen2.5-7B"],
                    "platform": "h100",
                    "gpus": 1,
                    "tps": r["tps"],
                    "thr": r["thr"],
                    "lat": r["lat"],
                    "memSaved": r["mem"],
                    "energy": r["energy"],
                    "ppl": r["ppl"],
                    "pplc": r["pplc"],
                    "id": r["id"],
                }
            )

    body = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    emit(
        {
            OUT: "/* Generated by scripts/build_dashboard_recommendations.py from "
            f"{out['source']}. Do not edit by hand. */\n"
            f"const RECO_DATA = {body};\n"
            'if (typeof module !== "undefined") module.exports = RECO_DATA;\n'
        },
        args.check,
    )
    print(
        f"{OUT.relative_to(ROOT)}: {len(out['contrasts'])} contrasts, {len(out['layouts'])} layout rows, "
        f"{len(out['lowbit'])} low-bit rows; evidence through {out['evidenceDate'][:10]}"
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
