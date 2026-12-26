"""
Official Public Financial Risk & Credit Default Dataset Loader with SHA-256 Provenance,
Row-Stateless Credit Ratio Engineering, FCA Monotone Risk Maps, and Protected-Group Audits.

Datasets (48,322 total borrower / corporate profiles):
  1. UCI Default of Credit Card Clients (OpenML 42477 / UCI #350): 30,000 rows, 22.12% default
  2. Statlog German Credit (OpenML 31 / UCI #144): 1,000 rows, 30.00% default
  3. Taiwanese Corporate Bankruptcy (UCI #572): 6,819 rows, 95 ratios, 3.23% bankruptcy
  4. Polish Companies Bankruptcy 3-Year (UCI #365): 10,503 rows, 64 ratios, 4.71% bankruptcy

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.io import arff

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


@dataclass
class CreditDataset:
    name: str
    display_name: str
    X: pd.DataFrame                       # Engineered row-stateless numeric feature matrix
    y: np.ndarray                         # Binary default/bankruptcy indicator in {0, 1}
    ead: np.ndarray                       # Exposure at Default (normalized mean = 1.0)
    lgd: float                            # Basel-III LGD parameter
    nim: float                            # Net Interest Margin spread
    basel_rho: float                      # Basel-III Vasicek asset correlation
    monotone_constraints: Dict[str, int]  # +1: higher value => higher PD; -1: higher => lower PD
    protected_cols: List[str]             # Columns dropped in FCA Fairness-Blind track
    fairness_groups: Dict[str, np.ndarray]  # Binary group indicators (1=privileged, 0=unprivileged) for audit
    sha256: str


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def featurize_credit_card_stateless(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Strictly row-stateless Basel-III credit card trajectory & utilization features."""
    # Rename OpenML x1..x23 to official UCI Credit Card mnemonics
    uci_names = [
        "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
        "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    ]
    X = df_raw.iloc[:, :23].copy()
    X.columns = uci_names
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(np.float64)

    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    bill_cols = ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
    pamt_cols = ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]

    pay_arr = X[pay_cols].to_numpy(dtype=np.float64)
    bill_arr = X[bill_cols].to_numpy(dtype=np.float64)
    pamt_arr = X[pamt_cols].to_numpy(dtype=np.float64)
    lim = np.maximum(X["LIMIT_BAL"].to_numpy(dtype=np.float64), 1.0)

    # Purely row-wise (stateless) credit risk trajectory ratios
    X["log_limit_bal"] = np.log1p(lim)
    X["max_pay_delay"] = np.max(pay_arr, axis=1)
    X["mean_pay_delay"] = np.mean(pay_arr, axis=1)
    X["delinq_months_cnt"] = np.sum(pay_arr >= 1.0, axis=1).astype(np.float64)
    X["severe_delinq_cnt"] = np.sum(pay_arr >= 2.0, axis=1).astype(np.float64)
    X["delinq_momentum"] = pay_arr[:, 0] - np.mean(pay_arr[:, 1:], axis=1)
    X["util_recent"] = np.clip(bill_arr[:, 0] / lim, -1.0, 5.0)
    X["util_mean6"] = np.clip(np.mean(bill_arr, axis=1) / lim, -1.0, 5.0)
    X["util_trend"] = np.clip((bill_arr[:, 0] - bill_arr[:, 5]) / lim, -5.0, 5.0)
    total_bill = np.maximum(np.sum(np.maximum(bill_arr, 0.0), axis=1), 1.0)
    total_pay = np.sum(np.maximum(pamt_arr, 0.0), axis=1)
    X["pay_to_bill_6m"] = np.clip(total_pay / total_bill, 0.0, 5.0)
    X["pay_to_lim_6m"] = np.clip(total_pay / (6.0 * lim), 0.0, 5.0)
    X["zero_pay_months"] = np.sum(pamt_arr <= 0.0, axis=1).astype(np.float64)
    return X


def load_uci_credit_card(data_dir: Path = DATA_DIR) -> CreditDataset:
    path = data_dir / "uci_credit_card_30k.csv"
    df = pd.read_csv(path)
    y = pd.to_numeric(df.iloc[:, -1], errors="coerce").astype(np.int64).to_numpy()
    X = featurize_credit_card_stateless(df)

    # Real normalized credit limit exposure (mean = 1.0)
    raw_lim = np.maximum(X["LIMIT_BAL"].to_numpy(dtype=np.float64), 1.0)
    ead = raw_lim / float(np.mean(raw_lim))

    # Strict economic monotonicity constraints (FCA-auditable)
    mono = {
        "PAY_0": 1, "PAY_2": 1, "PAY_3": 1, "PAY_4": 1, "PAY_5": 1, "PAY_6": 1,
        "max_pay_delay": 1, "mean_pay_delay": 1, "delinq_months_cnt": 1,
        "severe_delinq_cnt": 1, "log_limit_bal": -1, "LIMIT_BAL": -1,
    }
    fairness_groups = {
        "sex_female_vs_male": (X["SEX"].to_numpy() == 2).astype(np.int64),
        "age_ge35_vs_lt35": (X["AGE"].to_numpy() >= 35).astype(np.int64),
    }
    return CreditDataset(
        name="uci_credit_card",
        display_name="UCI Credit Card Default (30k)",
        X=X,
        y=y,
        ead=ead,
        lgd=0.45,
        nim=0.09,
        basel_rho=0.15,
        monotone_constraints=mono,
        protected_cols=["SEX", "AGE", "MARRIAGE"],
        fairness_groups=fairness_groups,
        sha256=sha256_file(path),
    )


def featurize_german_credit_stateless(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Strictly row-stateless deterministic encoding + debt-burden features for German Credit."""
    df = df_raw.drop(columns=["class"], errors="ignore").copy()

    # Extract protected group flags BEFORE encoding
    ps = df["personal_status"].astype(str)
    is_male = ps.str.startswith("male").astype(np.int64).to_numpy()
    is_age_ge25 = (pd.to_numeric(df["age"], errors="coerce").to_numpy() >= 25).astype(np.int64)
    fairness = {"sex_male_vs_female": is_male, "age_ge25_vs_lt25": is_age_ge25}

    # Explicit ordinal / deterministic domain encodings (stateless across rows!)
    ord_maps = {
        "checking_status": {"no checking": 0.0, "<0": 1.0, "0<=X<200": 2.0, ">=200": 3.0},
        "savings_status": {"no known savings": 0.0, "<100": 1.0, "100<=X<500": 2.0, "500<=X<1000": 3.0, ">=1000": 4.0},
        "employment": {"unemployed": 0.0, "<1": 1.0, "1<=X<4": 2.0, "4<=X<7": 3.0, ">=7": 4.0},
        "credit_history": {
            "no credits/all paid": 0.0, "all paid": 1.0, "existing paid": 2.0,
            "delayed previously": 3.0, "critical/other existing credit": 4.0,
        },
        "property_magnitude": {"no known property": 0.0, "life insurance": 1.0, "car": 2.0, "real estate": 3.0},
        "housing": {"for free": 0.0, "rent": 1.0, "own": 2.0},
        "job": {"unemp/unskilled non res": 0.0, "unskilled resident": 1.0, "skilled": 2.0, "high qualif/self emp/mgmt": 3.0},
        "own_telephone": {"none": 0.0, "yes": 1.0},
        "foreign_worker": {"no": 0.0, "yes": 1.0},
        "other_parties": {"none": 0.0, "co applicant": 1.0, "guarantor": 2.0},
        "other_payment_plans": {"none": 0.0, "stores": 1.0, "bank": 2.0},
        "personal_status": {"female div/dep/mar": 0.0, "male div/sep": 1.0, "male mar/wid": 2.0, "male single": 3.0},
    }
    out = pd.DataFrame(index=df.index)
    num_cols = ["duration", "credit_amount", "installment_commitment", "residence_since", "age", "existing_credits", "num_dependents"]
    for c in num_cols:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float64)

    for c, mp in ord_maps.items():
        out[c] = df[c].astype(str).map(mp).fillna(0.0).astype(np.float64)

    # Fixed vocabulary one-hot for loan purpose (stateless!)
    purposes = ["new car", "used car", "furniture/equipment", "radio/tv", "domestic appliance", "repairs", "education", "retraining", "business", "other"]
    p_str = df["purpose"].astype(str)
    for p in purposes:
        safe = "purpose_" + p.replace("/", "_").replace(" ", "_")
        out[safe] = (p_str == p).astype(np.float64)

    # Stateless economic debt-burden features
    dur = np.maximum(out["duration"].to_numpy(), 1.0)
    amt = np.maximum(out["credit_amount"].to_numpy(), 1.0)
    out["monthly_burden"] = amt / dur
    out["log_credit_amount"] = np.log1p(amt)
    out["burden_x_installment"] = (amt / dur) * out["installment_commitment"].to_numpy()
    return out, fairness


def load_german_credit(data_dir: Path = DATA_DIR) -> CreditDataset:
    path = data_dir / "german_credit_1k.csv"
    df = pd.read_csv(path)
    y = (df["class"].astype(str).str.lower() == "bad").astype(np.int64).to_numpy()
    X, fairness = featurize_german_credit_stateless(df)

    raw_amt = np.maximum(X["credit_amount"].to_numpy(dtype=np.float64), 1.0)
    ead = raw_amt / float(np.mean(raw_amt))

    mono = {
        "duration": 1,
        "credit_amount": 1,
        "log_credit_amount": 1,
        "installment_commitment": 1,
    }
    return CreditDataset(
        name="german_credit",
        display_name="Statlog German Credit (1k)",
        X=X,
        y=y,
        ead=ead,
        lgd=0.45,
        nim=0.09,   # Exact 5:1 Hofmann / Basel-III cost ratio
        basel_rho=0.15,
        monotone_constraints=mono,
        protected_cols=["personal_status", "age", "foreign_worker"],
        fairness_groups=fairness,
        sha256=sha256_file(path),
    )


def load_taiwanese_bankruptcy(data_dir: Path = DATA_DIR) -> CreditDataset:
    path = data_dir / "taiwanese_bankruptcy.csv"
    df = pd.read_csv(path)
    y = pd.to_numeric(df.iloc[:, 0], errors="coerce").astype(np.int64).to_numpy()
    X = df.iloc[:, 1:].copy()
    X.columns = [c.strip() for c in X.columns]
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(np.float64)

    # Stateless corporate distress composite
    X["leverage_to_roa"] = X["Debt ratio %"] / np.maximum(X["Net Income to Total Assets"] + 0.5, 0.05)

    mono = {}
    for col, sign in [
        ("Debt ratio %", 1),
        ("Borrowing dependency", 1),
        ("Liability to Equity", 1),
        ("ROA(C) before interest and depreciation before interest", -1),
        ("Net Income to Total Assets", -1),
        ("Equity to Liability", -1),
    ]:
        if col in X.columns:
            mono[col] = sign

    return CreditDataset(
        name="taiwanese_bankruptcy",
        display_name="Taiwanese Corporate Bankruptcy (6.8k)",
        X=X,
        y=y,
        ead=np.ones(len(y), dtype=np.float64),
        lgd=0.60,
        nim=0.06,   # 10:1 corporate bankruptcy loss/spread ratio
        basel_rho=0.24,
        monotone_constraints=mono,
        protected_cols=[],
        fairness_groups={},
        sha256=sha256_file(path),
    )


def load_polish_bankruptcy(data_dir: Path = DATA_DIR) -> CreditDataset:
    path = data_dir / "polish_3year.arff"
    raw_a, _ = arff.loadarff(path)
    df = pd.DataFrame(raw_a)
    y = df["class"].apply(lambda v: int(v.decode()) if isinstance(v, (bytes, bytearray)) else int(v)).to_numpy(dtype=np.int64)
    X = df.drop(columns=["class"]).apply(pd.to_numeric, errors="coerce").astype(np.float64)

    # Row-stateless accounting non-disclosure signal (distressed firms omit filings)
    X["missing_ratio_count"] = X.isna().sum(axis=1).astype(np.float64)

    # Official UCI #365 corporate ratio definitions:
    # Attr1: net profit / total assets (-1); Attr2: total liabilities / total assets (+1);
    # Attr3: working capital / total assets (-1); Attr7: EBIT / total assets (-1); Attr10: equity / total assets (-1)
    mono = {"Attr1": -1, "Attr2": 1, "Attr3": -1, "Attr7": -1, "Attr10": -1}
    return CreditDataset(
        name="polish_bankruptcy_3yr",
        display_name="Polish Corporate Bankruptcy 3Yr (10.5k)",
        X=X,
        y=y,
        ead=np.ones(len(y), dtype=np.float64),
        lgd=0.60,
        nim=0.06,   # 10:1 corporate bankruptcy loss/spread ratio
        basel_rho=0.24,
        monotone_constraints=mono,
        protected_cols=[],
        fairness_groups={},
        sha256=sha256_file(path),
    )


def write_credit_manifest(data_dir: Path = DATA_DIR) -> Dict[str, Dict[str, object]]:
    files = {
        "uci_credit_card_30k.csv": "OpenML 42477 / UCI #350 Default of Credit Card Clients (30,000 rows)",
        "german_credit_1k.csv": "OpenML 31 / UCI #144 Statlog German Credit (1,000 rows)",
        "taiwanese_bankruptcy.csv": "UCI #572 Taiwanese Bankruptcy Prediction (6,819 rows)",
        "polish_3year.arff": "UCI #365 Polish Companies Bankruptcy 3-Year (10,503 rows)",
    }
    manifest = {}
    for fn, src in files.items():
        p = data_dir / fn
        if p.exists():
            manifest[fn] = {"source": src, "bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
    out = data_dir / "manifest_sha256.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_all_credit_datasets(data_dir: Path = DATA_DIR) -> List[CreditDataset]:
    return [
        load_uci_credit_card(data_dir),
        load_german_credit(data_dir),
        load_taiwanese_bankruptcy(data_dir),
        load_polish_bankruptcy(data_dir),
    ]


if __name__ == "__main__":
    m = write_credit_manifest()
    for ds in load_all_credit_datasets():
        print(f"{ds.name:24s} | shape={ds.X.shape} | pos={int(ds.y.sum())}/{len(ds.y)} ({ds.y.mean()*100:.2f}%) | mono={len(ds.monotone_constraints)} | fair={list(ds.fairness_groups.keys())}")
