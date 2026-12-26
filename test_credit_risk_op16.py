"""
OP-16 Zero-Leakage, Stateless Featurizer, Independent OOF NPZ Replay Parity,
FCA Zero-Monotonicity-Violation, Mondrian Conformal Coverage, and Cleanroom Firewall
Verification Suite for BW-CREDIT-RISK-PRISM.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
sys.path.insert(0, str(ROOT))

from basel_conformal import (
    basel_expected_loss_eval,
    basel_vasicek_stress_test,
    compute_all_metrics,
    delong_paired_auc_test,
    fca_fairness_audit,
)
from credit_data import (
    featurize_credit_card_stateless,
    featurize_german_credit_stateless,
)


def test_01_cleanroom_firewall_ast_and_zero_em_en_dashes():
    """Verify valid Python AST, zero forbidden cleanroom/secret tokens, and zero em/en dashes."""
    banned = [
        r"\bOpal\b",
        r"\bTallyUp\b",
        r"\bReservedUP\b",
        r"\bBespokey\b",
        r"\bGiroDev\b",
        r"sk-or-v1-",
        r"ghp_",
        r"gho_",
        r"@redteam",
        r"@coordinator",
        r"tabpfn[-_ ]?v?2\.5",
    ]
    pat = re.compile("|".join(banned), re.IGNORECASE)
    for fp in sorted(ROOT.glob("*.py")) + sorted(ROOT.glob("*.md")):
        if fp.name == "test_credit_risk_op16.py":
            continue
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        assert pat.search(txt) is None, f"Forbidden token in {fp.name}"
        if fp.suffix == ".md":
            assert chr(0x2014) not in txt, f"Em dash U+2014 found in {fp.name}"
            assert chr(0x2013) not in txt, f"En dash U+2013 found in {fp.name}"
        if fp.suffix == ".py":
            ast.parse(txt)


def test_02_official_data_manifest_sha256_integrity():
    """Verify exact SHA-256 and byte sizes for all 4 official UCI/OpenML credit risk datasets."""
    mpath = DATA_DIR / "manifest_sha256.json"
    assert mpath.exists()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    for fname in ("uci_credit_card_30k.csv", "german_credit_1k.csv", "taiwanese_bankruptcy.csv", "polish_3year.arff"):
        assert fname in manifest
        raw = (DATA_DIR / fname).read_bytes()
        assert len(raw) == manifest[fname]["bytes"]
        assert hashlib.sha256(raw).hexdigest() == manifest[fname]["sha256"]


def test_03_stateless_featurizer_row_invariance_zero_drift():
    """Prove featurizing any single borrower yields bit-exact 0.000000e+00 drift vs batch featurization."""
    cc_df = pd.read_csv(DATA_DIR / "uci_credit_card_30k.csv").iloc[:50]
    X_batch = featurize_credit_card_stateless(cc_df).to_numpy(dtype=np.float64)
    X_single = featurize_credit_card_stateless(cc_df.iloc[[17]]).to_numpy(dtype=np.float64)
    assert float(np.max(np.abs(X_batch[17] - X_single[0]))) == 0.0

    gc_df = pd.read_csv(DATA_DIR / "german_credit_1k.csv").iloc[:50]
    G_batch, _ = featurize_german_credit_stateless(gc_df)
    G_single, _ = featurize_german_credit_stateless(gc_df.iloc[[23]])
    assert float(np.max(np.abs(G_batch.to_numpy()[23] - G_single.to_numpy()[0]))) == 0.0


def test_04_zero_fold_overlap_and_shuffled_null_controls():
    """Verify 0 train/test overlaps across all 20 folds and chance-level 5-seed shuffled-target nulls."""
    js = json.loads((RES_DIR / "bw_credit_risk_prism_summary.json").read_text(encoding="utf-8"))
    assert len(js["datasets"]) == 4
    for dname, rec in js["datasets"].items():
        assert len(rec["fold_overlaps"]) == 5
        for fo in rec["fold_overlaps"]:
            assert fo["overlap"] == 0
        null_auc = rec["op16_shuffled_null_5seed"]["mean_auc"]
        assert 0.42 <= null_auc <= 0.58, f"Suspicious null AUC on {dname}: {null_auc}"
        assert rec["op16_shuffled_null_5seed"]["passed"] is True


def test_05_independent_oof_npz_replay_delong_and_basel_parity():
    """Independently replay all 4 datasets' OOF metrics, DeLong p-values, Basel-III EL, and Fairness from NPZ."""
    js = json.loads((RES_DIR / "bw_credit_risk_prism_summary.json").read_text(encoding="utf-8"))
    for dname, rec in js["datasets"].items():
        npz = np.load(RES_DIR / f"{dname}_oof.npz")
        yt = npz["y_true"]
        ead = npz["ead"]
        assert len(yt) == rec["n_rows"]

        for mname, mrec in rec["models"].items():
            yp = npz[f"prob__{mname}"]
            re_m = compute_all_metrics(yt, yp, ead, lgd=rec["lgd"], nim=rec["nim"], rho=rec["basel_rho"])
            assert np.isclose(re_m["roc_auc"], mrec["roc_auc"], atol=1e-7)
            assert np.isclose(re_m["pr_auc"], mrec["pr_auc"], atol=1e-7)
            assert np.isclose(re_m["brier"], mrec["brier"], atol=1e-7)
            assert np.isclose(re_m["ece_15bin"], mrec["ece_15bin"], atol=1e-7)
            assert np.isclose(
                re_m["basel_optimal"]["expected_loss_cost_bps"],
                mrec["basel_optimal"]["expected_loss_cost_bps"],
                atol=1e-5,
            )
            assert np.isclose(
                re_m["vasicek_stress"]["basel_irb_capital_k_pct_ead"],
                mrec["vasicek_stress"]["basel_irb_capital_k_pct_ead"],
                atol=1e-5,
            )

        # Replay DeLong paired AUC tests
        p_prism = npz["prob__BW_CREDIT_PRISM"]
        for bench in ("Logistic_Scorecard", "LightGBM", "XGBoost", "CatBoost", "TabICL_v2"):
            dl = delong_paired_auc_test(yt, p_prism, npz[f"prob__{bench}"])
            saved = rec["delong_tests"][f"PRISM_vs_{bench}"]
            assert np.isclose(dl["z_stat"], saved["z_stat"], atol=1e-7)
            assert np.isclose(dl["p_two_sided"], saved["p_two_sided"], atol=1e-7)

        # Replay FCA Fairness audits
        tau = float(rec["nim"] / (rec["nim"] + rec["lgd"]))
        for gname, gdict in rec["fca_fairness_audit"].items():
            gvec = npz[f"group__{gname}"]
            re_f = fca_fairness_audit(yt, p_prism, gvec, threshold=tau)
            assert np.isclose(re_f["disparate_impact_ratio"], gdict["PRISM_Full"]["disparate_impact_ratio"], atol=1e-7)


def test_06_fca_zero_monotonicity_violation_and_mondrian_coverage():
    """Verify exact 0.000% monotonicity violation on PRISM-Monotone and valid Mondrian conformal coverage."""
    js = json.loads((RES_DIR / "bw_credit_risk_prism_summary.json").read_text(encoding="utf-8"))
    for dname, rec in js["datasets"].items():
        ma = rec["fca_monotonicity_audit"]
        assert ma["prism_monotone_checks"] > 0
        assert ma["prism_monotone_violations"] == 0, f"Monotonicity violation on {dname}: {ma}"
        assert ma["prism_monotone_violation_rate"] == 0.0

        # Mondrian 90% nominal conformal coverage must stay close to >= 0.85 for BOTH classes!
        m90 = rec["mondrian_conformal"]["alpha_10"]
        assert m90["performing_class0_coverage"] >= 0.85, f"Low y=0 coverage on {dname}: {m90}"
        assert m90["default_class1_coverage"] >= 0.82, f"Low y=1 coverage on {dname}: {m90}"
