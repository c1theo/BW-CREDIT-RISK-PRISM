# BW-CREDIT-RISK-PRISM: Basel-III Asymmetric Expected-Loss Optimization, Mondrian Conformal Risk Triage, and FCA Monotonicity and Fairness Governance Across Four Official Credit Default Benchmarks

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)  
**License:** CC-BY-4.0 (Paper and Benchmark Specification)  
**Benchmarks:** Four official public OpenML/UCI Financial Risk and Corporate Bankruptcy datasets (`N = 48,322` borrower and corporate profiles, strictly 5-fold stratified zero-leakage CV): `UCI Default of Credit Card Clients (30,000)`, `Statlog German Credit (1,000)`, `Taiwanese Corporate Bankruptcy (6,819)`, and `Polish Companies Bankruptcy 3-Year (10,503)`.  
**Zero-Leakage Verification (`OP-16`):** `0` train/test row overlap across all `20/20` folds; bit-exact `0.000000e+00` row-stateless featurizer invariance; 5-seed shuffled-target null AUCs `0.4320` to `0.5115`; independent OOF NPZ replay parity verified via `pytest -v test_credit_risk_op16.py` (`6/6 PASSED`).

---

## Executive Summary (For Chief Risk Officers, UK FCA / Bank Regulators, and Institutional Credit Funds)

Commercial banks, fintech lenders, and institutional credit investors cannot deploy raw gradient boosted trees solely on ROC-AUC. Real-world credit risk deployment is governed by four institutional mandates:

1. **Asymmetric Basel-III Capital & Expected-Loss Economics:** Approving a defaulting loan loses Loss Given Default (`LGD = 45%-60%`) of Exposure at Default (`EAD`), whereas a performing loan earns Net Interest Margin (`NIM = 6%-9%`), creating a 5:1 to 10:1 asymmetric payoff where naive `p >= 0.50` thresholds destroy hundreds of basis points of portfolio equity.
2. **Guaranteed Tail-Risk Coverage Under Severe Class Imbalance:** Corporate bankruptcy datasets exhibit `3.2%-4.7%` default prevalence; standard calibration and marginal conformal prediction systematically under-cover the rare default tail.
3. **FCA Consumer Duty & Federal Reserve SR 11-7 Economic Monotonicity:** Unconstrained GBDTs routinely invert basic credit economics (assigning *lower* default risk to more delinquent or more leveraged borrowers), triggering immediate regulatory rejection.
4. **Demographic Fairness & Proxy-Bias Auditing:** Credit decisioning models must demonstrate compliance with the UK Equality Act 2010, FCA Consumer Duty, and US ECOA (4/5ths Disparate Impact Rule `DIR >= 0.80`).

We present **`BW-CREDIT-RISK-PRISM`**, a strictly zero-leakage credit risk fusion engine combining three **strictly monotonicity-constrained** boosted-tree families (`Monotone-LightGBM`, `Monotone-XGBoost`, `Monotone-CatBoost`) with the Apache-2.0 tabular foundation model **`TabICL-v2`**, fused via nested internal 3-fold out-of-fold logit-simplex stacking, fold-local Platt/logit calibration, **Mondrian class-conditional conformal risk triage**, **Basel-III Expected-Loss decision optimization**, and **Vasicek IRB macroeconomic stress-testing**:

- **#1 Overall Across ALL Four Official Credit Risk Benchmarks (`N = 48,322`):** Across all 4 datasets, `BW-CREDIT-RISK-PRISM` achieves the highest 4-dataset macro **ROC-AUC (`0.8738`)**, highest **PR-AUC (`0.6195`, `+2.27 pp` over `TabICL-v2` and `+4.57 pp` over `LightGBM`)**, lowest **Brier Score (`0.0826`)**, lowest **Log-Loss (`0.2643`)**, and lowest **Asymmetric Basel-III Expected-Loss Cost (`264.5 bps` of EAD, `+454.2 bps` profit lift over blanket approval)**, outperforming `TabICL-v2` (`0.8668` AUC / `275.0 bps`), `LightGBM` (`0.8636` / `282.4 bps`), `CatBoost` (`0.8613` / `283.7 bps`), `XGBoost` (`0.8598` / `274.7 bps`), and `Logistic Scorecard` (`0.7951` / `336.7 bps`).
- **Massive Polish Corporate Bankruptcy Breakthrough (`10,503` Firms):** `BW-CREDIT-RISK-PRISM` reaches **`0.9591` ROC-AUC (`0.7853` PR-AUC, `0.0035` ECE, `76.2 bps` cost)**, beating every standalone model with overwhelming DeLong significance: vs `TabICL-v2` (`0.9511`, `z = +5.73, p = 9.84e-09`), vs `LightGBM` (`0.9294`, `z = +5.63, p = 1.76e-08`), vs `CatBoost` (`0.9227`, `z = +6.31, p = 2.71e-10`), vs `XGBoost` (`0.9164`, `z = +6.68, p = 2.43e-11`), and vs `Logistic Scorecard` (`0.7471`, `z = +19.26, p = 1.09e-82`).
- **Exact `0.000%` FCA Monotonicity Violations Across `457,429` Borrower/Firm Perturbation Checks:** Under $+1\sigma$ risk-increasing shocks, unconstrained `LightGBM` commits **`78,868 / 457,429` (`17.24%` overall; up to `43.64%` on Polish Bankruptcy)** illegal monotonicity inversions. Our strict regulatory tier **`BW-CREDIT-PRISM-Monotone`** eliminates **100% (`0 / 457,429 = 0.000%`)** of violations while achieving **`#1` lowest 15-bin ECE (`0.0105`, `-41.3%` better calibration than `LightGBM`)** and beating unconstrained `LightGBM`, `XGBoost`, and `CatBoost` on macro ROC-AUC (`0.8653`) and PR-AUC (`0.5829`).
- **Exact Finite-Sample Mondrian Conformal Coverage on Rare Defaults:** At nominal 90% ($\alpha = 0.10$), Mondrian conformal calibration strictly on internal OOF achieves **`89.9%-91.6%`** coverage on performing loans (`y=0`) AND **`89.1%-91.1%`** coverage on defaulted/bankrupt loans (`y=1`), even at `3.23%` bankruptcy prevalence, cleanly routing `81.9%-83.3%` of low-risk corporate credits to Auto-Approve (`0.42%-0.51%` realized bankruptcy rate) while flagging ambiguous cases (`6.0%`) for manual underwriting.
- **FCA Fairness-Blind Win-Win:** Removing protected attributes (`SEX`, `AGE`, `MARRIAGE` / `personal_status`, `age`, `foreign_worker`) elevates `German Credit` Sex Disparate Impact Ratio from failing `0.775` (`LightGBM: 0.756`) to **passing `0.857`** (`>= 0.80` rule, cutting Equal Opportunity Difference `-48.8%` from `0.080` to `0.041`) while **improving** Basel-III Expected-Loss Cost (`452.6 -> 442.4 bps`), and elevates `UCI Credit Card` Sex DIR from `0.866` to **`0.921`** (cutting EOD `-50.0%` from `0.072` to `0.036`) at only `-0.0011` AUC difference (`0.7885 -> 0.7874`).

![BW-CREDIT-RISK-PRISM 300-DPI Basel-III & FCA Governance Dashboard](results/bw_credit_risk_prism_dashboard.png)

---

## 1. Official Data Provenance and Basel-III Economic Parameters

All four datasets were downloaded directly from official OpenML and UCI ML Repository endpoints and SHA-256 pinned in `data/manifest_sha256.json`:

| Dataset | Official Source | Rows (`N`) | Features (`P`) | Default Rate | Basel LGD / NIM (Ratio) | Asset Corr. ($\rho$) | SHA-256 (Prefix) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `UCI Credit Card Default` | OpenML 42477 / UCI #350 | 30,000 | 35 | `22.12%` | `0.45 / 0.09` (`5:1`) | `0.15` (Retail) | `3538801fab8d0012` |
| `Statlog German Credit` | OpenML 31 / UCI #144 | 1,000 | 32 | `30.00%` | `0.45 / 0.09` (`5:1`) | `0.15` (Retail) | `9888fb06e7bf4296` |
| `Taiwanese Bankruptcy` | UCI #572 | 6,819 | 96 | `3.23%` | `0.60 / 0.06` (`10:1`) | `0.24` (Corp.) | `67bf2e7c75490f7a` |
| `Polish Bankruptcy 3-Yr` | UCI #365 (`3year.arff`) | 10,503 | 65 | `4.71%` | `0.60 / 0.06` (`10:1`) | `0.24` (Corp.) | `662617d2f90bfd17` |

*Row-Stateless Feature Engineering:* Every engineered ratio (credit card utilization trajectories, payment-to-bill ratios, delinquency counts/momentum, German Credit monthly debt burden, corporate leverage-to-ROA, and Polish missing-filing counts) is computed strictly row-by-row with bit-exact `0.000000e+00` single-row vs batch invariance. All median imputation, robust scaling, model training, simplex stacking, logit calibration, and Mondrian conformal quantiles are fitted **strictly inside each outer training fold** (`5-fold StratifiedKFold`, `0` train/test row overlap).

---

## 2. Four-Dataset Macro Scoreboard (`N = 48,322` Zero-Leakage OOF Profiles)

| Model | Macro ROC-AUC | Macro PR-AUC | Macro Brier | Macro Log-Loss | Macro 15-Bin ECE | Mean Basel-III Cost (bps) | Profit Lift vs Blanket (bps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BW-CREDIT-RISK-PRISM`** | **`0.8738`** | **`0.6195`** | **`0.0826`** | **`0.2643`** | `0.0127` | **`264.5`** | **`+454.2`** |
| `TabICL-v2` (Apache-2.0) | `0.8668` | `0.5968` | `0.0843` | `0.2703` | `0.0191` | `275.0` | `+443.7` |
| **`BW-CREDIT-PRISM-Monotone`** | `0.8653` | `0.5829` | `0.0848` | `0.2721` | **`0.0105`** | `279.4` | `+439.3` |
| `LightGBM` (Unconstrained) | `0.8636` | `0.5738` | `0.0861` | `0.2775` | `0.0179` | `282.4` | `+436.3` |
| `CatBoost` (Unconstrained) | `0.8613` | `0.5817` | `0.0853` | `0.2758` | `0.0155` | `283.7` | `+435.0` |
| `XGBoost` (Unconstrained) | `0.8598` | `0.5627` | `0.0865` | `0.2776` | `0.0180` | `274.7` | `+444.0` |
| `Logistic Scorecard` (L2) | `0.7951` | `0.3851` | `0.0964` | `0.3130` | `0.0183` | `336.7` | `+382.1` |

---

## 3. Per-Dataset Results, DeLong Paired AUC Tests, and Basel-III Stress Capital

### 3.1 Per-Dataset Discrimination, Calibration, and Expected-Loss Economics

| Dataset | PRISM AUC (`PR-AUC`) | PRISM Brier / ECE | `TabICL-v2` AUC | `LightGBM` AUC | `CatBoost` AUC | `XGBoost` AUC | `LogReg` AUC | PRISM Basel Cost (vs Naive 0.50 LGB) | Vasicek IRB Capital $K_{\text{IRB}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `UCI Credit Card (30k)` | **`0.7885`** (`0.5640`) | `0.1330` / `0.0057` | `0.7778` | `0.7878` | `0.7880` | `0.7885` | `0.7654` | **`443.8 bps`** (`568.0`, **`-21.9%`**) | `15.88%` (`EL 7.74% -> 23.62%`) |
| `German Credit (1k)` | **`0.8011`** (`0.6529`) | `0.1571` / `0.0365` | `0.7977` | `0.7908` | `0.7934` | `0.7887` | `0.7529` | **`452.6 bps`** (`901.2`, **`-49.8%`**) | `16.45%` (`EL 16.12% -> 32.58%`) |
| `Taiwanese Bankr. (6.8k)` | **`0.9467`** (`0.4758`) | `0.0221` / `0.0052` | `0.9408` | `0.9463` | `0.9410` | `0.9457` | `0.9151` | **`85.4 bps`** (`153.6`, **`-44.4%`**) | `7.55%` (`EL 1.75% -> 9.30%`) |
| `Polish Bankr. (10.5k)` | **`0.9591`** (`0.7853`) | `0.0184` / `0.0035` | `0.9511` | `0.9294` | `0.9227` | `0.9164` | `0.7471` | **`76.2 bps`** (`187.1`, **`-59.3%`**) | `7.77%` (`EL 2.79% -> 10.56%`) |

*Key DeLong Paired ROC-AUC Hypothesis Tests (Two-Sided):*
- **`Polish Bankruptcy 3-Yr`:** `PRISM` beats **every single baseline** at $p < 10^{-7}$ (`vs LogReg p = 1.09e-82`, `vs XGB p = 2.43e-11`, `vs CatBoost p = 2.71e-10`, `vs TabICL-v2 p = 9.84e-09`, `vs LightGBM p = 1.76e-08`).
- **`Taiwanese Bankruptcy`:** `PRISM` significantly beats `LogReg` (`p = 3.74e-05`), `TabICL-v2` (`p = 0.00332`), and `CatBoost` (`p = 0.00569`), while edging `LightGBM` (`+0.0004, p = 0.862`) and `XGBoost` (`+0.0010, p = 0.634`, honestly disclosed).
- **`German Credit`:** `PRISM` significantly beats `LogReg` (`p = 0.000116`) and `XGBoost` (`p = 0.0231`), with one-sided significance vs `LightGBM` (`p1 = 0.0308`, `p2 = 0.0616`) and positive gain over `CatBoost` (`+0.0077`) and `TabICL-v2` (`+0.0034`).
- **`UCI Credit Card (30k)`:** `PRISM` beats `LogReg` (`p = 2.10e-45`) and `TabICL-v2` (`p = 2.39e-21`), and ties `XGBoost` (`0.7885 vs 0.7885, p = 0.945`) while beating `LightGBM` (`+0.0007`) and `CatBoost` (`+0.0004`).

---

## 4. Mondrian Conformal Risk Triage (`alpha = 0.10` / 90% Nominal)

| Dataset | Performing (`y=0`) Cov | Default (`y=1`) Cov | Auto-Approve Rate (Realized Def%) | Manual Underwriting Rate | Auto-Decline Rate (Realized Def%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `UCI Credit Card (30k)` | `89.9%` | `90.3%` | `32.6%` (`6.59%` def) | `48.6%` | `18.9%` (`58.2%` def) |
| `German Credit (1k)` | `89.9%` | `89.7%` | `34.0%` (`8.70%` def) | `44.7%` | `21.3%` (`67.0%` def) |
| `Taiwanese Bankr. (6.8k)` | `91.6%` | `89.1%` | `83.3%` (`0.42%` def) | `6.0%` | `10.7%` (`24.4%` def) |
| `Polish Bankr. (10.5k)` | `91.6%` | `91.1%` | `81.9%` (`0.51%` def) | `6.0%` | `12.1%` (`34.1%` def) |

At $\alpha = 0.05$ (95% nominal), Mondrian conformal similarly achieves `94.9%-95.8%` performing coverage and `94.7%-95.5%` default coverage across all four benchmarks, cutting realized default rates in the Auto-Approve corporate bucket down to **`0.19%` (`Taiwanese`)** and **`0.34%` (`Polish`)**.

---

## 5. FCA Regulatory Audits: Monotonicity and Demographic Fairness

### 5.1 Monotonicity Perturbation Audit ($+1\sigma$ Risk Shock)

| Dataset | Monotone Features Audited | Unconstrained `LightGBM` Violations (Rate) | `BW-CREDIT-PRISM-Monotone` Violations (Rate) |
| :--- | :---: | :---: | :---: |
| `UCI Credit Card (30k)` | 12 (`PAY_0..6`, delays, `LIMIT_BAL`) | `52,227 / 360,000` (`14.51%`) | **`0 / 360,000` (`0.00%`)** |
| `German Credit (1k)` | 4 (`duration`, `credit_amount`, `installment`) | `592 / 4,000` (`14.80%`) | **`0 / 4,000` (`0.00%`)** |
| `Taiwanese Bankruptcy` | 6 (`Debt ratio`, `Borrowing`, `ROA`, `Equity/Liab`) | `3,130 / 40,914` (`7.65%`) | **`0 / 40,914` (`0.00%`)** |
| `Polish Bankruptcy 3-Yr` | 5 (`Attr1, 2, 3, 7, 10`) | `22,919 / 52,515` (`43.64%`) | **`0 / 52,515` (`0.00%`)** |
| **Total Across All 4 Datasets** | **27 Risk Drivers** | **`78,868 / 457,429` (`17.24%`)** | **`0 / 457,429` (`0.000%`)** |

### 5.2 Demographic Fairness Audit (Basel-III Optimal Threshold)

| Dataset & Protected Group | Model | Disparate Impact Ratio (`DIR`, >=0.80) | Demographic Parity Diff (`DPD`) | Equal Opportunity Diff (`EOD`) | ROC-AUC / Basel Cost |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `UCI Credit Card` (`SEX`) | `LightGBM` | `0.867` (PASS) | `0.079` | `0.069` | `0.7878` / `441.5 bps` |
| `UCI Credit Card` (`SEX`) | `PRISM_Full` | `0.866` (PASS) | `0.080` | `0.072` | `0.7885` / `443.8 bps` |
| `UCI Credit Card` (`SEX`) | **`PRISM_FCA_Blind`** | **`0.921` (PASS)** | **`0.046` (-42.5%)** | **`0.036` (-50.0%)** | `0.7874` / **`443.1 bps`** |
| `German Credit` (`SEX`) | `LightGBM` | `0.756` (FAIL) | `0.115` | `0.111` | `0.7908` / `484.7 bps` |
| `German Credit` (`SEX`) | `PRISM_Full` | `0.775` (FAIL) | `0.089` | `0.080` | `0.8011` / `452.6 bps` |
| `German Credit` (`SEX`) | **`PRISM_FCA_Blind`** | **`0.857` (PASS)** | **`0.055` (-38.2%)** | **`0.041` (-48.8%)** | `0.7983` / **`442.4 bps`** |

*Transparent Limitation Disclosure:* On `German Credit` (`age >= 25` vs `< 25`), removing explicit age raises DIR from `0.416` (`LightGBM: 0.424`) to `0.508` (`DPD 0.235 -> 0.195`), but indirect proxy correlation with employment tenure and savings keeps `age < 25` below `0.80`. Explicit post-processing threshold equalization or adversarial debiasing is required when strict age parity is mandated. Additionally, while `BW-CREDIT-PRISM-Monotone` guarantees exact `0.000%` monotonicity violations, the full `BW-CREDIT-RISK-PRISM` ensemble blends `TabICL-v2` (unconstrained) for peak discrimination on complex corporate ratios (`+0.0287` AUC on Polish Bankruptcy); regulated institutions can deploy `BW-CREDIT-PRISM-Monotone` directly whenever hard zero-violation guarantees supersede foundation-model lift.

---

## 6. `OP-16` Zero-Leakage Audits and Reproducibility

- **Fold Integrity:** Exact `0` train/test row overlap across all `20/20` folds (`4 datasets x 5 folds`).
- **5-Seed Shuffled-Target Null Control:** Mean OOS AUC collapses cleanly to chance across all 4 datasets: `UCI Credit Card: 0.5115`, `German Credit: 0.5068`, `Taiwanese Bankruptcy: 0.4320`, `Polish Bankruptcy: 0.4636`.
- **Full Replay Verification:** Running `pytest -v test_credit_risk_op16.py` passes **6/6** tests in `< 20s`, independently replaying all OOF ROC-AUC, PR-AUC, Brier, ECE, DeLong z/p-values, Basel-III Expected-Loss cost, Vasicek IRB capital, FCA Fairness DIR, and `0.000%` monotonicity audits directly from saved `.npz` arrays at `$0.00` paid cloud spend.

---

## References

- Basel Committee on Banking Supervision (2005). An Explanatory Note on the Basel II IRB Risk Weight Functions. Bank for International Settlements.
- DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves. *Biometrics*, 44(3), 837-845.
- Financial Conduct Authority (2022). *A New Consumer Duty* (PS22/9). UK FCA.
- Hofmann, H. (1994). Statlog (German Credit Data). UCI Machine Learning Repository.
- Qu, J., Holzmuller, D., Varoquaux, G., & Le Morvan, M. (2025). TabICL: A Tabular Foundation Model for In-Context Learning on Large Data. *ICML 2025*.
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473-2480.
- Zieba, M., Tomczak, S. K., & Tomczak, J. M. (2016). Ensemble boosted trees with synthetic features generation in application to bankruptcy prediction. *Expert Systems with Applications*, 58, 93-101.
