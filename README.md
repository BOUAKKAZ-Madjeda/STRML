# ☕😴 Power Nap vs Coffee — Effectiveness Analysis

A complete data science pipeline applied to a dataset of 500 participants who underwent either a Power Nap or Coffee intervention, measuring effects on alertness, productivity, and mood.

---

## 📊 Dataset Overview

| Property        | Value |
| --------------- | ----- |
| Participants    | 500   |
| Features        | 11    |
| Coffee group    | 261   |
| Power Nap group | 239   |
| Age range       | 18–44 |

**Key features:** `age`, `occupation`, `sleep_hours_previous_night`, `intervention_type`, `intervention_duration_minutes`, `alertness_score_before/after`, `productivity_rating`, `mood_rating`, `side_effects`

---

## 🛠️ Technologies Used

- **Python 3.x** — core language
- **Pandas / NumPy** — data manipulation and numerical operations
- **Matplotlib / Seaborn** — static visualizations
- **Plotly** — interactive visualizations
- **SciPy** — statistical tests (t-test, chi-square, z-score)
- **Scikit-learn** — Linear Regression modeling and evaluation
- **Streamlit** — interactive dashboard deployment

---

## 📁 Project Structure

```
├── power_nap_vs_coffee_effectiveness_dataset.csv
├── Home_Work.py         # Initial exploration & Plotly visuals
├── lab1.py              # Data loading, groupby, value counts
├── Lab2.py              # Probability, distributions, t-test, CLT
├── Lab4.py              # Preprocessing & feature engineering
├── Lab5.py              # Full EDA pipeline
├── Lab6_LinearRegression.py  # Linear Regression modeling
├── streamlit_app.py     # Streamlit dashboard (all steps)
└── README.md
```

---

## 🔬 Full Pipeline

### Step 1 — Data Collection

Loaded a structured CSV with 500 rows and 11 columns covering participant demographics, intervention details, and outcome metrics.

### Step 2 — Preprocessing (`Lab4.py`)

- Replaced `"None"`, `"N/A"`, and empty strings with `NaN`
- Cast numeric columns with `pd.to_numeric(errors='coerce')`
- Stripped and lowercased all text columns
- Dropped rows with missing `participant_id` or `age`
- **Feature Engineering:** created `alertness_gain = alertness_after − alertness_before`
- **Encoding for modeling:** `intervention_binary` (Nap=1, Coffee=0); `occupation_enc` (LabelEncoder)

### Step 3 — Exploratory Data Analysis (`Lab5.py`, `Home_Work.py`)

- Age distribution is uniform (18–44) — no clustering bias
- Dataset nearly balanced: 52% Coffee vs 48% Power Nap
- **Power Nap shows ~+17 pts average improvement vs ~+11 pts for Coffee**
- Power Nap consistently outperforms Coffee across all occupation types
- Coffee users show higher outcome variance (inconsistent results)
- `alertness_before` ↔ `alertness_after` has the strongest correlation (r ≈ 0.88)
- Independent t-test: p < 0.05 → **statistically significant difference** between groups

### Step 4 — Linear Regression Modeling (`Lab6_LinearRegression.py`)

See full interpretation in the section below.

---

## 📈 Linear Regression — Results & Interpretation

### Model Configuration

- **Algorithm:** Ordinary Least Squares (OLS) via `sklearn.linear_model.LinearRegression`
- **Target variable:** `alertness_score_after`
- **Features (6):** age, sleep_hours_previous_night, intervention_duration_minutes, alertness_score_before, intervention_binary, occupation_enc
- **Train/Test split:** 80% / 20% (random_state=42)

### Performance Metrics

| Metric        | Value        | Interpretation                                           |
| ------------- | ------------ | -------------------------------------------------------- |
| **R² (test)** | **0.878**    | Model explains **87.8%** of variance in alertness scores |
| **RMSE**      | **3.98 pts** | Predictions are off by ~4 alertness points on average    |

### Coefficients

| Feature                         | Coefficient | Interpretation                                                                   |
| ------------------------------- | ----------- | -------------------------------------------------------------------------------- |
| `alertness_score_before`        | **+1.021**  | Dominant predictor — baseline alertness almost perfectly transfers to post-score |
| `intervention_binary` (Nap=1)   | **+6.103**  | Power Nap adds ~6 alertness points over Coffee, all else equal                   |
| `sleep_hours_previous_night`    | **+0.170**  | Each extra hour of prior sleep adds 0.17 alertness points                        |
| `age`                           | +0.034      | Negligible effect                                                                |
| `intervention_duration_minutes` | −0.016      | Negligible — duration (15 vs 30 min) has minimal marginal impact                 |
| `occupation_enc`                | −0.297      | Small negative effect; likely reflects grouping artifact of encoding             |
| **Intercept**                   | **+8.309**  | Baseline offset when all features are zero                                       |

### Key Interpretations

1. **Baseline is the strongest driver:** `alertness_score_before` (coeff ≈ 1.02) explains most of the variance. Participants who start more alert end more alert — the intervention adds on top of this baseline.

2. **Power Nap is the better intervention:** The binary intervention feature contributes **+6.1 points** in favour of Power Nap. This is statistically meaningful and confirms the EDA finding.

3. **Sleep matters — but modestly:** Prior night's sleep adds 0.17 pts/hour. While small per unit, sleeping 3 extra hours would add ~0.5 pts, so it's a real but secondary factor.

4. **Duration has negligible impact:** Whether 15 or 30 minutes, the marginal alertness gain from duration alone is near zero (coeff = −0.016). Quality of intervention type matters more than duration.

5. **Model assumptions are met:** Residuals are randomly distributed around zero with no visible pattern, confirming linearity and homoscedasticity assumptions hold. The model is well-specified.

---

## 🚀 Running the Dashboard

```bash
# Install dependencies
pip install streamlit pandas numpy matplotlib seaborn scikit-learn scipy

# Launch
streamlit run streamlit_app.py
```

The dashboard includes 5 sections:

- **Overview** — dataset summary and feature descriptions
- **Preprocessing** — steps applied and missing value analysis
- **EDA** — distributions, comparisons, and correlations (with sidebar filters)
- **Modeling** — regression results, coefficients, residuals, and full interpretation
- **Predict** — interactive predictor for your own alertness score

---

## 🏆 Key Findings

| Finding             | Detail                                            |
| ------------------- | ------------------------------------------------- |
| Best intervention   | **Power Nap** (+17 pts vs +11 pts for Coffee)     |
| Model accuracy      | R² = 0.878 on held-out test set                   |
| Top predictor       | `alertness_score_before` (coeff ≈ 1.02)           |
| Intervention effect | +6.1 pts advantage for Power Nap                  |
| Statistical test    | t-test p < 0.05 — difference is significant       |
| Side effects        | Coffee → Anxiety & Crash; Nap → mainly Grogginess |
