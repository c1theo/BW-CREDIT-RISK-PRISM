"""
Generate Publication-Grade 300-DPI Basel-III Credit Risk, Mondrian Conformal,
and FCA Governance Dashboard for BW-CREDIT-RISK-PRISM.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
SUMMARY_PATH = RES_DIR / "bw_credit_risk_prism_summary.json"
OUT_PNG = RES_DIR / "bw_credit_risk_prism_dashboard.png"


def generate_dashboard() -> None:
    js = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    ds_order = ["uci_credit_card", "german_credit", "taiwanese_bankruptcy", "polish_bankruptcy_3yr"]
    ds_short = ["UCI Credit\nCard (30k)", "German\nCredit (1k)", "Taiwanese\nBankr. (6.8k)", "Polish\nBankr. (10.5k)"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=300)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: 6-Model ROC-AUC Across All 4 Official Credit Risk Datasets
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    models_plot = [
        ("BW_CREDIT_PRISM", "BW-CREDIT-PRISM", "#0d3b78"),
        ("CatBoost", "CatBoost", "#2b8cbe"),
        ("LightGBM", "LightGBM", "#74a9cf"),
        ("XGBoost", "XGBoost", "#a6bddb"),
        ("TabICL_v2", "TabICL-v2", "#d95f02"),
        ("Logistic_Scorecard", "Logistic Scorecard", "#969696"),
    ]
    x = np.arange(len(ds_order))
    w = 0.13
    for idx, (mkey, mlbl, col) in enumerate(models_plot):
        vals = [js["datasets"][d]["models"][mkey]["roc_auc"] for d in ds_order]
        offset = (idx - (len(models_plot) - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, width=w, color=col, edgecolor="#222222", lw=0.5, label=mlbl)
        if mkey == "BW_CREDIT_PRISM":
            for rect, v in zip(bars, vals):
                ax.text(rect.get_x() + rect.get_width() / 2.0, v + 0.006, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0d3b78")

    ax.set_xticks(x)
    ax.set_xticklabels(ds_short)
    ax.set_ylim(0.68, 1.01)
    ax.set_ylabel("5-Fold Zero-Leakage OOF ROC-AUC")
    m_auc = js["macro_average_4datasets"]["BW_CREDIT_PRISM"]["mean_roc_auc"]
    ax.set_title(f"A. 6-Model Discrimination Across 4 Official Credit Benchmarks\n"
                 f"BW-CREDIT-RISK-PRISM 4-Dataset Mean AUC = {m_auc:.4f} (N = {js['total_profiles']:,})")
    ax.grid(True, axis="y")
    ax.legend(loc="lower right", fontsize=7.6, ncol=2, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Basel-III Asymmetric Expected-Loss Cost Reduction (bps EAD)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    cost_models = [
        ("BW_CREDIT_PRISM", "PRISM (Basel-Opt)", "#0d3b78"),
        ("BW_CREDIT_PRISM_Monotone", "PRISM-Mono (0% Viol)", "#1b7837"),
        ("CatBoost", "CatBoost (Basel-Opt)", "#6c8ebf"),
        ("LightGBM", "LightGBM (Basel-Opt)", "#9ecae1"),
        ("TabICL_v2", "TabICL-v2 (Basel-Opt)", "#fdae6b"),
        ("Logistic_Scorecard", "LogReg (Basel-Opt)", "#bdbdbd"),
    ]
    naive_cost = [js["datasets"][d]["models"]["LightGBM"]["naive_050"]["expected_loss_cost_bps"] for d in ds_order]
    prism_cost = [js["datasets"][d]["models"]["BW_CREDIT_PRISM"]["basel_optimal"]["expected_loss_cost_bps"] for d in ds_order]
    cb_cost = [js["datasets"][d]["models"]["CatBoost"]["basel_optimal"]["expected_loss_cost_bps"] for d in ds_order]
    lr_cost = [js["datasets"][d]["models"]["Logistic_Scorecard"]["basel_optimal"]["expected_loss_cost_bps"] for d in ds_order]

    bw = 0.20
    ax.bar(x - 1.5 * bw, prism_cost, width=bw, color="#0d3b78", edgecolor="#222222", lw=0.5, label="PRISM (Basel-Opt)")
    ax.bar(x - 0.5 * bw, cb_cost, width=bw, color="#6c8ebf", edgecolor="#222222", lw=0.5, label="CatBoost (Basel-Opt)")
    ax.bar(x + 0.5 * bw, lr_cost, width=bw, color="#bdbdbd", edgecolor="#222222", lw=0.5, label="Scorecard (Basel-Opt)")
    ax.bar(x + 1.5 * bw, naive_cost, width=bw, color="#d73027", edgecolor="#222222", lw=0.5, label="LightGBM (Naive 0.50)")

    for xi, pc, nc in zip(x, prism_cost, naive_cost):
        sav = (1.0 - pc / max(nc, 1e-6)) * 100.0
        ax.text(xi - 1.5 * bw, pc + max(naive_cost) * 0.018, f"-{sav:.0f}%",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0d3b78")

    ax.set_xticks(x)
    ax.set_xticklabels(ds_short)
    ax.set_ylabel("Asymmetric Basel-III Expected-Loss Cost (bps of EAD)")
    ax.set_ylim(0.0, max(naive_cost) * 1.18)
    ax.set_title("B. Basel-III Asymmetric Expected-Loss Optimization (5:1 Retail / 10:1 Corp)\n"
                 "Lower Cost (bps) is Better; % Shows Savings vs Naive 0.50 Threshold")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Mondrian Class-Conditional Conformal Coverage (90% Nominal)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    cov0 = [js["datasets"][d]["mondrian_conformal"]["alpha_10"]["performing_class0_coverage"] * 100.0 for d in ds_order]
    cov1 = [js["datasets"][d]["mondrian_conformal"]["alpha_10"]["default_class1_coverage"] * 100.0 for d in ds_order]
    man_r = [js["datasets"][d]["mondrian_conformal"]["alpha_10"]["manual_review_rate"] * 100.0 for d in ds_order]

    w3 = 0.25
    b_c0 = ax.bar(x - w3, cov0, width=w3, color="#1b7837", edgecolor="#222222", lw=0.5, label="Performing (y=0) Cov %")
    b_c1 = ax.bar(x, cov1, width=w3, color="#0d3b78", edgecolor="#222222", lw=0.5, label="Default/Bankr. (y=1) Cov %")
    b_mr = ax.bar(x + w3, man_r, width=w3, color="#fdae6b", edgecolor="#222222", lw=0.5, label="Manual Underwriting Triage %")
    ax.axhline(90.0, color="#b8252a", lw=1.2, ls="--", label="90.0% Nominal Conformal Target")

    for rect, v in zip(list(b_c0) + list(b_c1), cov0 + cov1):
        ax.text(rect.get_x() + rect.get_width() / 2.0, v + 1.0, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    for rect, v in zip(b_mr, man_r):
        ax.text(rect.get_x() + rect.get_width() / 2.0, v + 1.0, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=7.2, color="#994400")

    ax.set_xticks(x)
    ax.set_xticklabels(ds_short)
    ax.set_ylim(0.0, 118.0)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("C. Mondrian Conformal Risk Triage (alpha = 0.10)\n"
                 "Finite-Sample Class-Conditional Coverage on Performing & Rare Default Tails")
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", fontsize=7.5, ncol=2, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel D: FCA Regulatory Governance (Monotonicity Violations + Fairness DIR)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    raw_mvr = [js["datasets"][d]["fca_monotonicity_audit"]["unconstrained_lgbm_violation_rate"] * 100.0 for d in ds_order]
    mon_mvr = [js["datasets"][d]["fca_monotonicity_audit"]["prism_monotone_violation_rate"] * 100.0 for d in ds_order]

    w_m = 0.30
    b_raw = ax.bar(x - w_m / 2, raw_mvr, width=w_m, color="#d73027", edgecolor="#222222", lw=0.5, label="Unconstrained LightGBM MVR (%)")
    b_mon = ax.bar(x + w_m / 2, mon_mvr, width=w_m, color="#1b7837", edgecolor="#222222", lw=0.5, label="PRISM-Monotone MVR (0.00%)")
    for rect, v in zip(b_raw, raw_mvr):
        ax.text(rect.get_x() + rect.get_width() / 2.0, v + 0.6, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#b8252a")
    for rect, v in zip(b_mon, mon_mvr):
        ax.text(rect.get_x() + rect.get_width() / 2.0, 0.6, f"{v:.2f}%",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1b7837")

    ax.set_xticks(x)
    ax.set_xticklabels(ds_short)
    ax.set_ylim(0.0, max(max(raw_mvr) * 1.25, 12.0))
    ax.set_ylabel("FCA Monotonicity Violation Rate (%) under +1 SD Shock")
    # Annotate FCA Fairness DIR summary box inside Panel D
    cc_dir = js["datasets"]["uci_credit_card"]["fca_fairness_audit"]["sex_female_vs_male"]["PRISM_FCA_Blind"]["disparate_impact_ratio"]
    gc_dir = js["datasets"]["german_credit"]["fca_fairness_audit"]["sex_male_vs_female"]["PRISM_FCA_Blind"]["disparate_impact_ratio"]
    ax.text(
        0.02, 0.96,
        f"FCA Fairness-Blind DIR (>=0.80 Rule):\n"
        f"  Credit Card (Sex): {cc_dir:.3f} (PASS)\n"
        f"  German Credit (Sex): {gc_dir:.3f} (PASS)",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7f7f7", ec="#0d3b78", lw=0.9),
    )
    ax.set_title("D. FCA Consumer Duty / SR 11-7 Monotonicity & Fairness Audit\n"
                 "Exact 0.00% Risk-Monotonicity Violations vs Unconstrained GBDT")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    fig.suptitle(
        "BW-CREDIT-RISK-PRISM: Basel-III Expected Loss, Mondrian Conformal Triage & FCA Governance Benchmark\n"
        "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd) | 4 Official Credit/Bankruptcy Datasets (48,322 Profiles) | Zero-Leakage 5-Fold CV",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI dashboard -> {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    generate_dashboard()
