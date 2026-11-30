# Anti-Money Laundering (AML) Transaction Anomaly Detection

An end-to-end machine learning and network analytics pipeline designed to detect illicit financial transactions in a highly imbalanced dataset (**5.07 million transactions**, **0.102% laundering rate**).

## Project Highlights & Analytical Rigor

* **Multi-Source Data Validation:** Cross-verified `HI-Small_Trans.csv` against `HI-Small_accounts.csv` (100% composite key match across 518,581 accounts) and `HI-Small_Patterns.txt` (identifying 370 laundering scenarios covering 61.99% of positive cases, while avoiding target leakage by excluding pattern flags from model features).
* **Temporal Distribution Shift Discovery:** Exploratory analysis revealed a severe regime change between **Sept 1–10** (5.07M transactions, 0.089% laundering rate) and **Sept 11–18** (1,108 ACH-only transactions, 59.12% laundering rate). To prevent biased evaluation, the dataset was split chronologically and the post-Sept 10 window was isolated as a dedicated **Shift Stress-Test Set**.
* **Leakage-Free Rolling Network Features:** Engineered historical behavioral velocity metrics (`Sender_Tx_Count_1H`, `Sender_Tx_Count_24H`, `Receiver_Tx_Count_24H`) using strictly backward-looking time windows (`closed="left"`), nearly **doubling recall** on unseen test data.

---

## Data Splitting Strategy (Chronological)

| Split | Date Range | Total Transactions | Laundering Cases | Laundering Rate |
| :--- | :--- | :---: | :---: | :---: |
| **Train** | Sept 1 – Sept 6 | 3,248,921 | 2,530 | 0.078% |
| **Validation** | Sept 7 – Sept 8 | 965,524 | 1,036 | 0.107% |
| **Test** | Sept 9 – Sept 10 | 862,792 | 956 | 0.111% |
| **Shift Set** | Sept 11 – Sept 18 | 1,108 | 655 | 59.116% |

---

## Model Performance Comparison (Test Set)

Thresholds were tuned on the Validation set to maximize F1-score prior to final evaluation on the Test set:

| Model | Precision | Recall | F1-Score | PR-AUC | True Positives (TP) | False Positives (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 0.0174 | 0.0586 | 0.0269 | 0.0079 | 56 | 3,159 |
| **LightGBM (Base Features)** | **0.1611** | 0.0805 | 0.1074 | **0.0607** | 77 | **401** |
| **LightGBM (+ Network Features)** | 0.0976 | **0.1517** | **0.1188** | 0.0588 | **145** | 1,341 |

### Operational Trade-off & Key Takeaways
* **High-Precision Mode (LightGBM Base):** Achieves **16.1% precision** with only 401 false alarms across 862K transactions—ideal when compliance investigation capacity is strictly limited.
* **High-Recall Mode (LightGBM + Network):** Adding 1-hour and 24-hour rolling transaction counts increases detected laundering cases by **+88%** (from 77 to 145), proving the predictive power of temporal graph velocity.
* **Concept Drift Monitoring:** On the isolated Sept 11–18 **Shift Set**, LightGBM achieved **85.7% precision** and **0.776 PR-AUC** due to the structural shift toward ACH-only activity, highlighting the necessity of continuous drift monitoring in production AML systems.

---

## Repository Structure

* `01_eda_and_data_profiling.ipynb`: Initial data profiling, class imbalance analysis, currency/payment format risk breakdown, and temporal activity patterns.
* `02_feature_engineering_and_modeling.ipynb`: Multi-table integration, distribution shift isolation, leakage-free rolling feature engineering, Logistic Regression vs. LightGBM modeling, and feature importance analysis.
* `*.csv`: Exported test and shift evaluation metrics and confusion matrix summaries.

## Tech Stack
`Python` • `Pandas` • `NumPy` • `Scikit-Learn` • `LightGBM` • `SciPy (Sparse Matrices)` • `Matplotlib`
![Distribution Shift](shift_chart.png)
