"""
Basel-III Expected-Loss Cost Engine, Mondrian Conformal Default-Probability Calibration,
Vasicek IRB Macroeconomic Stress-Testing, DeLong Paired AUC Test, and FCA Monotonicity
& Demographic Fairness Audits.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


# ---------------------------------------------------------------------------
# Proper Calibration Metrics & DeLong (1988) Paired ROC-AUC Hypothesis Test
# ---------------------------------------------------------------------------

def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """15-bin quantile-aware / uniform Expected Calibration Error (ECE)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (yp >= edges[i]) & (yp <= edges[i + 1])
        else:
            mask = (yp >= edges[i]) & (yp < edges[i + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(yt[mask])) - float(np.mean(yp[mask])))
    return float(ece)


def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Bank credit-scoring Kolmogorov-Smirnov (KS) separation statistic."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    pos = yp[yt == 1]
    neg = yp[yt == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    return float(stats.ks_2samp(pos, neg).statistic)


def _delong_midranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    midranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        midranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return midranks


def delong_paired_auc_test(
    y_true: np.ndarray,
    prob_model: np.ndarray,
    prob_bench: np.ndarray,
) -> Dict[str, float]:
    """
    Fast Sun-Xu (2014) exact DeLong (1988) paired test comparing ROC-AUC(model) vs ROC-AUC(bench).
    Positive z => model has HIGHER AUC than bench.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    pm = np.asarray(prob_model, dtype=np.float64)
    pb = np.asarray(prob_bench, dtype=np.float64)

    pos_mask = yt == 1
    neg_mask = yt == 0
    m = int(np.sum(pos_mask))
    n = int(np.sum(neg_mask))
    if m < 2 or n < 2:
        return {"auc_diff": 0.0, "z_stat": 0.0, "p_two_sided": 1.0, "p_one_sided_better": 0.5}

    preds = np.vstack([pm, pb])  # (2, m+n)
    V10 = np.empty((2, m), dtype=np.float64)
    V01 = np.empty((2, n), dtype=np.float64)
    aucs = np.empty(2, dtype=np.float64)

    for k in range(2):
        p_pos = preds[k, pos_mask]
        p_neg = preds[k, neg_mask]
        all_p = np.concatenate([p_pos, p_neg])
        tz = _delong_midranks(all_p)
        tx = _delong_midranks(p_pos)
        ty = _delong_midranks(p_neg)
        V10[k] = (tz[:m] - tx) / n
        V01[k] = 1.0 - (tz[m:] - ty) / m
        aucs[k] = float(np.mean(V10[k]))

    S10 = np.cov(V10, ddof=1)
    S01 = np.cov(V01, ddof=1)
    S = S10 / m + S01 / n
    var_diff = float(S[0, 0] + S[1, 1] - 2.0 * S[0, 1])
    diff = float(aucs[0] - aucs[1])
    if var_diff <= 1e-18:
        return {"auc_diff": diff, "z_stat": 0.0, "p_two_sided": 1.0, "p_one_sided_better": 0.5}
    z = diff / np.sqrt(var_diff)
    p_two = float(2.0 * stats.norm.sf(abs(z)))
    p_one = float(stats.norm.sf(z))
    return {"auc_diff": diff, "z_stat": float(z), "p_two_sided": p_two, "p_one_sided_better": p_one}


# ---------------------------------------------------------------------------
# Basel-III Asymmetric Expected-Loss Cost & Vasicek IRB Capital Engine
# ---------------------------------------------------------------------------

def basel_expected_loss_eval(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ead: np.ndarray,
    lgd: float,
    nim: float,
    threshold: float | None = None,
) -> Dict[str, float]:
    """
    Evaluate real realized portfolio credit economics under Basel-III asymmetric loss:
      - Approve loan i iff y_prob[i] < threshold (default Bayes-optimal tau* = nim / (nim + lgd)).
      - Realized Profit per loan i:
          +ead[i] * nim   if approved AND y_true[i] == 0 (performing)
          -ead[i] * lgd   if approved AND y_true[i] == 1 (default loss)
           0.0            if declined
      - Realized Asymmetric Misclassification Cost (opportunity loss vs oracle):
          ead[i] * lgd    if False Negative (approved a defaulter)
          ead[i] * nim    if False Positive (declined a performing borrower)
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    ea = np.asarray(ead, dtype=np.float64)
    tau = float(nim / (nim + lgd)) if threshold is None else float(threshold)

    approve = yp < tau
    realized_profit = np.where(approve, np.where(yt == 0, ea * nim, -ea * lgd), 0.0)
    # Regret / asymmetric cost relative to omniscient oracle
    asym_cost = np.where(approve & (yt == 1), ea * lgd, np.where((~approve) & (yt == 0), ea * nim, 0.0))
    # Blanket approve-all baseline profit for lift comparison
    blanket_profit = np.where(yt == 0, ea * nim, -ea * lgd)

    total_ead = max(float(np.sum(ea)), 1e-12)
    return {
        "threshold": tau,
        "approval_rate": float(np.mean(approve)),
        "approved_default_rate": float(np.mean(yt[approve])) if np.any(approve) else 0.0,
        "net_profit_bps": float(10000.0 * np.sum(realized_profit) / total_ead),
        "blanket_profit_bps": float(10000.0 * np.sum(blanket_profit) / total_ead),
        "profit_lift_vs_blanket_bps": float(10000.0 * (np.sum(realized_profit) - np.sum(blanket_profit)) / total_ead),
        "expected_loss_cost_bps": float(10000.0 * np.sum(asym_cost) / total_ead),
    }


def basel_vasicek_stress_test(
    y_prob: np.ndarray,
    ead: np.ndarray,
    lgd: float,
    rho: float,
) -> Dict[str, float]:
    """
    Basel-III IRB Asymptotic Single Risk Factor (ASRF / Vasicek 2002) Macro Stress-Testing:
      PD_stress(q) = Phi( (Phi^{-1}(PD) + sqrt(rho) * Phi^{-1}(q)) / sqrt(1 - rho) )
      K_IRB = LGD * (PD_stress(0.999) - PD)
    Connects borrower-level calibrated PDs directly to macroeconomic recession severity.
    """
    pd_clip = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    ea = np.asarray(ead, dtype=np.float64)
    w = ea / max(float(np.sum(ea)), 1e-12)

    z_pd = stats.norm.ppf(pd_clip)
    denom = np.sqrt(1.0 - rho)
    pd_adverse = stats.norm.cdf((z_pd + np.sqrt(rho) * stats.norm.ppf(0.95)) / denom)
    pd_severe = stats.norm.cdf((z_pd + np.sqrt(rho) * stats.norm.ppf(0.999)) / denom)

    el_base = float(np.sum(w * pd_clip * lgd)) * 100.0       # % of EAD
    el_adverse = float(np.sum(w * pd_adverse * lgd)) * 100.0 # % of EAD (1-in-20 yr recession)
    el_severe = float(np.sum(w * pd_severe * lgd)) * 100.0   # % of EAD (Basel 99.9% tail)
    k_irb = el_severe - el_base                              # Regulatory IRB capital charge (%)
    return {
        "mean_pd_pct": float(np.sum(w * pd_clip) * 100.0),
        "baseline_el_pct_ead": el_base,
        "adverse_95_el_pct_ead": el_adverse,
        "severe_999_el_pct_ead": el_severe,
        "basel_irb_capital_k_pct_ead": k_irb,
        "stress_multiplier_999": float(el_severe / max(el_base, 1e-6)),
    }


# ---------------------------------------------------------------------------
# Mondrian Class-Conditional Conformal Prediction (Finite-Sample Coverage)
# ---------------------------------------------------------------------------

def fit_mondrian_conformal(
    y_cal: np.ndarray,
    prob_cal: np.ndarray,
    alpha: float = 0.10,
) -> Tuple[float, float]:
    """
    Exact Vovk et al. (2005) Mondrian class-conditional conformal thresholds fitted
    STRICTLY on held-out internal calibration data (ZERO test leakage!).
      - For y=0 (performing): nonconformity score s_0(x) = p(x)   (high PD is nonconforming)
      - For y=1 (default):    nonconformity score s_1(x) = 1 - p(x) (low PD is nonconforming)
    Guarantees P(0 in C(X) | Y=0) >= 1 - alpha AND P(1 in C(X) | Y=1) >= 1 - alpha.
    """
    yc = np.asarray(y_cal, dtype=np.int64)
    pc = np.asarray(prob_cal, dtype=np.float64)

    s0 = pc[yc == 0]
    s1 = 1.0 - pc[yc == 1]

    def _conf_q(scores: np.ndarray, a: float) -> float:
        n = len(scores)
        if n == 0:
            return 1.0
        level = min(1.0, float(np.ceil((n + 1) * (1.0 - a)) / n))
        return float(np.quantile(scores, level, method="higher"))

    q0 = _conf_q(s0, alpha)
    q1 = _conf_q(s1, alpha)
    return q0, q1


def evaluate_mondrian_conformal(
    y_test: np.ndarray,
    prob_test: np.ndarray,
    q0: float,
    q1: float,
    alpha: float = 0.10,
) -> Dict[str, float]:
    """
    Evaluate Mondrian conformal prediction sets on unseen test fold:
      - 0 in C(x) iff p(x) <= q0
      - 1 in C(x) iff (1 - p(x)) <= q1  <=>  p(x) >= 1 - q1
    3-Tier Basel-III Risk Triage:
      - Auto-Approve:   C(x) = {0}
      - Manual Review:  C(x) = {0, 1}
      - Auto-Decline:   C(x) = {1}
    """
    yt = np.asarray(y_test, dtype=np.int64)
    pt = np.asarray(prob_test, dtype=np.float64)

    in_0 = pt <= q0
    in_1 = (1.0 - pt) <= q1

    cov_marginal = float(np.mean(np.where(yt == 1, in_1, in_0)))
    cov_class0 = float(np.mean(in_0[yt == 0])) if np.any(yt == 0) else float("nan")
    cov_class1 = float(np.mean(in_1[yt == 1])) if np.any(yt == 1) else float("nan")

    auto_approve = in_0 & (~in_1)
    auto_decline = in_1 & (~in_0)
    manual_review = in_0 & in_1
    empty_set = (~in_0) & (~in_1)

    return {
        "alpha": alpha,
        "nominal_target": 1.0 - alpha,
        "marginal_coverage": cov_marginal,
        "performing_class0_coverage": cov_class0,
        "default_class1_coverage": cov_class1,
        "avg_set_size": float(np.mean(in_0.astype(np.float64) + in_1.astype(np.float64))),
        "auto_approve_rate": float(np.mean(auto_approve)),
        "manual_review_rate": float(np.mean(manual_review)),
        "auto_decline_rate": float(np.mean(auto_decline)),
        "empty_set_rate": float(np.mean(empty_set)),
        "auto_approve_default_rate": float(np.mean(yt[auto_approve])) if np.any(auto_approve) else 0.0,
        "auto_decline_default_rate": float(np.mean(yt[auto_decline])) if np.any(auto_decline) else 0.0,
    }


# ---------------------------------------------------------------------------
# FCA Demographic Fairness Audit (UK Equality Act 2010 / Consumer Duty)
# ---------------------------------------------------------------------------

def fca_fairness_audit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    group_indicator: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    """
    Audit credit approval decisions (approve = y_prob < threshold) across demographic groups:
      - DIR (Disparate Impact Ratio): P(approve | unpriv) / P(approve | priv) (FCA / US 4/5ths rule >= 0.80)
      - DPD (Demographic Parity Diff): |P(approve | priv) - P(approve | unpriv)|
      - EOD (Equal Opportunity Diff): |P(approve | Y=0, priv) - P(approve | Y=0, unpriv)|
      - Calibration Gap: |mean(p - y | priv) - mean(p - y | unpriv)|
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    g = np.asarray(group_indicator, dtype=np.int64)
    approve = yp < threshold

    m1 = g == 1
    m0 = g == 0
    if not np.any(m1) or not np.any(m0):
        return {"dir": 1.0, "dpd": 0.0, "eod": 0.0, "calib_gap": 0.0}

    ar1 = float(np.mean(approve[m1]))
    ar0 = float(np.mean(approve[m0]))
    dir_val = float(min(ar0, ar1) / max(ar0, ar1, 1e-8))
    dpd = abs(ar1 - ar0)

    # Equal opportunity on truly creditworthy (Y=0) applicants
    good1 = m1 & (yt == 0)
    good0 = m0 & (yt == 0)
    eod = abs(float(np.mean(approve[good1])) - float(np.mean(approve[good0]))) if (np.any(good1) and np.any(good0)) else 0.0
    cal_gap = abs(float(np.mean(yp[m1] - yt[m1])) - float(np.mean(yp[m0] - yt[m0])))
    return {
        "approval_rate_group1": ar1,
        "approval_rate_group0": ar0,
        "disparate_impact_ratio": dir_val,
        "demographic_parity_diff": dpd,
        "equal_opportunity_diff": eod,
        "calibration_gap": cal_gap,
        "passes_four_fifths_rule": bool(dir_val >= 0.80),
    }


def compute_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ead: np.ndarray,
    lgd: float,
    nim: float,
    rho: float,
) -> Dict[str, object]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return {
        "roc_auc": float(roc_auc_score(yt, yp)),
        "pr_auc": float(average_precision_score(yt, yp)),
        "brier": float(brier_score_loss(yt, yp)),
        "log_loss": float(log_loss(yt, yp)),
        "ece_15bin": expected_calibration_error(yt, yp, n_bins=15),
        "ks_stat": ks_statistic(yt, yp),
        "basel_optimal": basel_expected_loss_eval(yt, yp, ead, lgd=lgd, nim=nim, threshold=None),
        "naive_050": basel_expected_loss_eval(yt, yp, ead, lgd=lgd, nim=nim, threshold=0.50),
        "vasicek_stress": basel_vasicek_stress_test(yp, ead, lgd=lgd, rho=rho),
    }
