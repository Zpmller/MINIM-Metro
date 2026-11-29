"""Generate comparison charts from MINIM-Metro 2-task benchmark JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_benchmark(benchmark_json: str, output_png: str) -> str:
    rows = json.loads(Path(benchmark_json).read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)

    offsets_p1 = {
        "MINIM-Metro (Ours)": (6, -10),
        "Necessity-Only": (6, 4),
        "Rule (goal, role) Mean": (6, -6),
        "Local DP (eps=1.0)": (6, 4),
        "Local DP (eps=2.0)": (6, -9),
        "k-Anonymity (k=3)": (6, 4),
        "k-Anonymity (k=5)": (6, -9),
        "Full Observation": (-48, -12),
    }

    # Panel 1: CI Utility vs Leakage (TCNP vs TISL)
    ax = axes[0]
    for r in rows:
        is_ours = "MINIM-Metro" in r["method"]
        ax.scatter(
            r["tisl"], r["tcnp"],
            s=140 if is_ours else 70,
            marker="*" if is_ours else "o",
            color="#d62728" if is_ours else "#1f77b4",
            zorder=5 if is_ours else 3,
        )
        dx, dy = offsets_p1.get(r["method"], (5, 4))
        ax.annotate(
            r["method"],
            (r["tisl"], r["tcnp"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.5,
            fontweight="bold" if is_ours else "normal",
        )
    ax.set_xlabel("TISL (Task-Irrelevant Sensitive Leakage, lower is better)")
    ax.set_ylabel("TCNP (Task-Critical Preservation, higher is better)")
    ax.set_title("Contextual Integrity Trade-off")
    ax.set_xlim(-0.05, 1.08)
    ax.set_ylim(0.40, 1.06)
    ax.grid(True, linestyle="--", alpha=0.35)

    offsets_p2 = {
        "Necessity-Only": (-48, 6),
        "Full Observation": (-52, -12),
        "Local DP (eps=1.0)": (6, -4),
        "Local DP (eps=2.0)": (6, 5),
        "k-Anonymity (k=3)": (6, 4),
        "k-Anonymity (k=5)": (6, -8),
        "Rule (goal, role) Mean": (-58, -12),
    }

    # Panel 2: Downstream Utility (Flow MAE vs Re-ID ASR@1)
    ax = axes[1]
    for r in rows:
        is_ours = "MINIM-Metro" in r["method"]
        ax.scatter(
            r["reid_asr1"], r["flow_mae"],
            s=140 if is_ours else 70,
            marker="*" if is_ours else "s",
            color="#d62728" if is_ours else "#2ca02c",
            zorder=5 if is_ours else 3,
        )
        dx, dy = offsets_p2.get(r["method"], (5, 4))
        ax.annotate(
            r["method"],
            (r["reid_asr1"], r["flow_mae"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.5,
            fontweight="bold" if is_ours else "normal",
        )
    ax.set_xlabel("Published-Data Re-ID ASR@1 (lower is better)")
    ax.set_ylabel("Station 30-min Flow MAE (lower is better)")
    ax.set_title("Flow Utility vs. Published-Data Re-ID Risk")
    ax.set_xlim(-0.05, 1.08)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel 3: Action Breakdown (Keep / Abstract / Remove)
    ax = axes[2]
    names = [r["method"] for r in rows]
    keeps = [r["keep_rate"] for r in rows]
    absts = [r["abstract_rate"] for r in rows]
    rems = [r["remove_rate"] for r in rows]
    y = range(len(names))
    ax.barh(y, keeps, label="Keep", color="#4c72b0")
    ax.barh(y, absts, left=keeps, label="Abstract", color="#dd8452")
    left_rem = [k + a for k, a in zip(keeps, absts)]
    ax.barh(y, rems, left=left_rem, label="Remove", color="#55a868")
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Node Action Fraction")
    ax.set_title("K / A / R Policy Distribution")
    ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    out_p = Path(output_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return str(out_p)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="results/metro/benchmark_results.json")
    p.add_argument("--output", default="results/metro/metro_pareto_comparison.png")
    args = p.parse_args()
    print("Saved:", plot_benchmark(args.input, args.output))


if __name__ == "__main__":
    main()
