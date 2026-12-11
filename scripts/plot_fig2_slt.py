"""
Figure 2 for the SLT paper (replaces the dropped privacy--utility pareto).

Two panels, both from cached CPU results (no GPU):
 (a) Speaker suppression DEPTH: adaptive linear speaker-probe accuracy vs number
     of erased directions (PAP rank r / Family C subspace K). PAP drives to the
     chance floor; Family C at its operating point (K=20) saturates far above it.
 (b) Robustness to a NONLINEAR attacker: linear vs two-layer-MLP adaptive probe,
     for the speaker (69-way, CV) and emotion (7-way, in-domain RST) targets.
     Linear erasure holds against the MLP for high-cardinality speaker but
     collapses for low-cardinality emotion.

Run (CPU, on host):  python3 "/raid/home/stek/ssepanta/SLT 2026/src/plot_fig2_slt.py"
Writes fig2_leakage_slt.{pdf,png} into figures/ and images/ (the tex include).
"""
from __future__ import annotations
import json
from pathlib import Path

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from slt_config import REPO as ROOT, RESULTS as RES  # noqa: E402
FIG = Path(os.environ.get("SLT_FIGURES", ROOT / "figures"))
# optional: also drop a copy where the LaTeX source expects it
IMG = Path(os.environ["SLT_PAPER_IMAGES"]) if os.environ.get("SLT_PAPER_IMAGES") else None

C_FAMC = "#c44e52"   # Family C (red)
C_PAP = "#4c72b0"    # PAP (blue)
C_CHANCE = "#555555"

# 69 = the 71 selected CV speakers minus the 2 without a gender label, which
# the probe label loader drops (dropna); LEACE full rank is therefore 69-1 = 68.
SPK_CHANCE = 1.0 / 69.0
EMO_CHANCE = 1.0 / 7.0


def load():
    pap = json.load(open(RES / "leace_privacy_sweep_cv_slt.json"))
    famc = json.load(open(RES / "family_c_sweep_slt.json"))
    mlp_cv = json.load(open(RES / "mlp_probe_compare_cv_slt.json"))["results"]
    mlp_emo = json.load(open(RES / "mlp_probe_compare_rst_indomain_slt.json"))["results"]
    # Panel (a) depth curves (adaptive linear speaker probe)
    pap_curve = [(p["rank"], p["spk"] * 100) for p in pap["curve"] if p["rank"] >= 1]
    K = famc["K_values"]
    famc_curve = [(k, famc["sweep"][str(k)]["cv"]["speaker_id"] * 100) for k in K]
    # Panel (b) linear vs MLP
    bpanel = {
        "spk": {
            "Family C": (mlp_cv["family_c"]["linear"]["spk"] * 100,
                         mlp_cv["family_c"]["mlp"]["spk"] * 100),
            "PAP": (mlp_cv["pap"]["linear"]["spk"] * 100,
                    mlp_cv["pap"]["mlp"]["spk"] * 100),
        },
        "emo": {
            "Family C": (mlp_emo["family_c_k6"]["linear"]["emotion"] * 100,
                         mlp_emo["family_c_k6"]["mlp"]["emotion"] * 100),
            "PAP": (mlp_emo["pap_leace"]["linear"]["emotion"] * 100,
                    mlp_emo["pap_leace"]["mlp"]["emotion"] * 100),
        },
    }
    return pap_curve, famc_curve, bpanel


def panel_a(ax, pap_curve, famc_curve):
    px, py = zip(*pap_curve)
    fx, fy = zip(*famc_curve)
    ax.plot(fx, fy, "-o", color=C_FAMC, ms=5, lw=1.6, label=r"Family C (subspace $K$)")
    ax.plot(px, py, "-s", color=C_PAP, ms=5, lw=1.6, label=r"PAP (rank $r$)")

    # operating points
    # PAP full erasure = last point; Family C reported K=20
    pr, pv = pap_curve[-1]
    ax.scatter([pr], [pv], marker="*", s=230, color=C_PAP, zorder=6,
               edgecolor="white", linewidth=0.6)
    # label matches the value reported throughout the paper (Tables III/IV): 5.5%
    ax.annotate(f"($r{{=}}{pr}$) 5.5%", xy=(pr, pv), xytext=(11, 8.5),
                textcoords="data", fontsize=7.5, color=C_PAP,
                ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=C_PAP, lw=0.6, alpha=0.6))
    k20 = dict(famc_curve)[20]
    ax.scatter([20], [k20], marker="o", s=120, facecolor="none",
               edgecolor=C_FAMC, linewidth=1.8, zorder=6)
    ax.annotate(f"($K{{=}}20$) {k20:.1f}%", (20, k20),
                textcoords="offset points", xytext=(13, -1), fontsize=7.5,
                color=C_FAMC, ha="left", va="center")

    ax.axhline(SPK_CHANCE * 100, ls=":", lw=1.1, color=C_CHANCE)

    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlim(0.9, 80)
    ax.set_ylim(-2, 82)
    ax.set_xlabel(r"Erased directions (rank $r$ / subspace $K$)", fontsize=9)
    ax.set_ylabel(r"Speaker accuracy (%) $\downarrow$", fontsize=9)
    ax.set_title(r"(a) Speaker suppression depth", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)
    ax.grid(True, which="both", ls=":", lw=0.4, alpha=0.5)


def panel_b(ax, bpanel):
    # x layout: Speaker half (FC, PAP), gap, Emotion half (FC, PAP)
    centers = {"spk_FC": 0.0, "spk_PAP": 1.0, "emo_FC": 2.7, "emo_PAP": 3.7}
    w = 0.36
    order = [("spk", "Family C", "spk_FC"), ("spk", "PAP", "spk_PAP"),
             ("emo", "Family C", "emo_FC"), ("emo", "PAP", "emo_PAP")]
    colors = {"Family C": C_FAMC, "PAP": C_PAP}
    for tgt, meth, key in order:
        lin, mlp = bpanel[tgt][meth]
        c = colors[meth]
        x = centers[key]
        ax.bar(x - w / 2, lin, w, color=c, alpha=0.5, hatch="////",
               edgecolor="white", linewidth=0.5)
        ax.bar(x + w / 2, mlp, w, color=c, alpha=1.0,
               edgecolor="white", linewidth=0.5)
        ax.text(x - w / 2, lin + 1.5, f"{lin:.0f}", ha="center", fontsize=7,
                color=c)
        ax.text(x + w / 2, mlp + 1.5, f"{mlp:.0f}", ha="center", fontsize=7,
                color=c, fontweight="bold")

    # chance lines per half
    ax.plot([-0.5, 1.5], [SPK_CHANCE * 100] * 2, ls=":", lw=1.1, color=C_CHANCE)
    ax.plot([2.2, 4.2], [EMO_CHANCE * 100] * 2, ls=":", lw=1.1, color=C_CHANCE)

    ax.set_xticks([centers[k] for k in ["spk_FC", "spk_PAP", "emo_FC", "emo_PAP"]])
    ax.set_xticklabels([r"Family C", "PAP", r"Family C", "PAP"], fontsize=8)
    # half labels
    ax.text(0.5, -18, "Speaker (69-way, CV)", ha="center", fontsize=8.5)
    ax.text(3.2, -18, "Emotion (7-way, RST)", ha="center", fontsize=8.5)
    ax.axvline(1.85, ls="-", lw=0.6, color="0.8")

    ax.set_ylim(0, 100)
    ax.set_xlim(-0.7, 4.4)
    ax.set_ylabel(r"Attribute accuracy (%) $\downarrow$", fontsize=9)
    ax.set_title(r"(b) Robustness to a nonlinear (MLP) attacker", fontsize=10)
    handles = [Patch(facecolor="0.5", alpha=0.5, hatch="////", edgecolor="white",
                     label=r"linear probe $\pi^{(1)}$"),
               Patch(facecolor="0.5", alpha=1.0, edgecolor="white",
                     label=r"MLP probe $\pi^{(1)}$")]
    ax.legend(handles=handles, fontsize=7.5, loc="upper left", framealpha=0.9)
    ax.grid(True, axis="y", ls=":", lw=0.4, alpha=0.5)


def main():
    plt.rcParams.update({"text.usetex": False, "font.size": 9,
                         "axes.linewidth": 0.8})
    pap_curve, famc_curve, bpanel = load()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.55))
    panel_a(axes[0], pap_curve, famc_curve)
    panel_b(axes[1], bpanel)
    fig.subplots_adjust(bottom=0.26, wspace=0.28, left=0.07, right=0.985,
                        top=0.9)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig2_leakage_slt.pdf", dpi=200)
    fig.savefig(FIG / "fig2_leakage_slt.png", dpi=200)
    if IMG is not None:  # optional copy into the LaTeX source tree
        IMG.mkdir(parents=True, exist_ok=True)
        fig.savefig(IMG / "fig2_leakage_slt.png", dpi=200)
    print(f"[Done] wrote fig2_leakage_slt.{{pdf,png}} to {FIG}")
    print(f"  PAP depth: {pap_curve[0]} ... {pap_curve[-1]}")
    print(f"  FamC depth: {famc_curve[0]} ... {famc_curve[-1]}  (K=20 -> {dict(famc_curve)[20]:.1f})")
    print(f"  panel-b spk: {bpanel['spk']}")
    print(f"  panel-b emo: {bpanel['emo']}")


if __name__ == "__main__":
    main()
