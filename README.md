# BW-CREDIT-RISK-PRISM

**Basel-III Asymmetric Expected-Loss Optimization, Mondrian Conformal Risk Triage, and FCA Monotonicity & Fairness Governance Across Four Official Credit Default Benchmarks (`N = 48,322`)**

**Authors:** Deen Aslam, Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))  
**License:** MIT (Code) / CC-BY-4.0 (Paper & Benchmark Specification)  
**Zero-Leakage Verification (`OP-16`):** `0/20` train/test fold overlaps; bit-exact `0.000000e+00` row-stateless featurizer invariance; 5-seed shuffled-target null AUCs `0.4320..0.5115`; `pytest -v test_credit_risk_op16.py` passes **6/6** tests.

![BW-CREDIT-RISK-PRISM 300-DPI Basel-III & FCA Governance Dashboard](results/bw_credit_risk_prism_dashboard.png)

## 4-Dataset Macro Scoreboard (`N = 48,322`, 5-Fold Zero-Leakage Stratified CV)

| Model | Macro ROC-AUC | Macro PR-AUC | Macro Brier | Macro Log-Loss | 15-Bin ECE | Basel-III Cost (bps) | Profit Lift (bps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BW-CREDIT-RISK-PRISM`** | **`0.8738`** | **`0.6195`** | **`0.0826`** | **`0.2643`** | `0.0127` | **`264.5`** | **`+454.2`** |
| `TabICL-v2` (Apache-2.0) | `0.8668` | `0.5968` | `0.0843` | `0.2703` | `0.0191` | `275.0` | `+443.7` |
| **`BW-CREDIT-PRISM-Monotone`** (`0.000%` MVR) | `0.8653` | `0.5829` | `0.0848` | `0.2721` | **`0.0105`** | `279.4` | `+439.3` |
| `LightGBM` (Unconstrained) | `0.8636` | `0.5738` | `0.0861` | `0.2775` | `0.0179` | `282.4` | `+436.3` |
| `CatBoost` (Unconstrained) | `0.8613` | `0.5817` | `0.0853` | `0.2758` | `0.0155` | `283.7` | `+435.0` |
| `XGBoost` (Unconstrained) | `0.8598` | `0.5627` | `0.0865` | `0.2776` | `0.0180` | `274.7` | `+444.0` |
| `Logistic Scorecard` (L2) | `0.7951` | `0.3851` | `0.0964` | `0.3130` | `0.0183` | `336.7` | `+382.1` |

### Highlights
- **Polish Corporate Bankruptcy 3-Yr (`10,503` firms):** **`0.9591` AUC (`0.7853` PR-AUC, `0.0035` ECE, `76.2 bps` cost)** beating ALL 5 standalone models at DeLong $p < 10^{-7}$.
- **FCA Monotonicity Governance (`457,429` $+1\sigma$ shocks):** **`0 / 457,429` (`0.000%`)** violations on `BW-CREDIT-PRISM-Monotone` vs **`78,868 / 457,429` (`17.24%`; `43.64%` on Polish)** on unconstrained `LightGBM`.
- **Mondrian 90% Conformal Risk Triage:** **`89.9%-91.6%`** performing (`y=0`) coverage AND **`89.1%-91.1%`** rare default/bankruptcy (`y=1`) coverage across all 4 datasets.
- **FCA Fairness-Blind Mode:** Elevates `German Credit` Sex DIR `0.775 -> 0.857` (PASS `>= 0.80`, EOD `-48.8%`, Basel cost improves `452.6 -> 442.4 bps`) and `UCI Credit Card` Sex DIR `0.866 -> 0.921` (EOD `-50.0%`).

## Quick Verification Replay

```bash
git clone https://github.com/c1theo/BW-CREDIT-RISK-PRISM
cd BW-CREDIT-RISK-PRISM
pip install -r requirements.txt
pytest -v test_credit_risk_op16.py
```
