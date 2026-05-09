import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error

# =============================
# 1. LOAD & PREPARE DATA
# =============================
df = pd.read_csv("power_nap_vs_coffee_effectiveness_dataset.csv")

# Feature engineering
df['alertness_improvement'] = df['alertness_score_after'] - df['alertness_score_before']

# Encode categorical variables
le = LabelEncoder()
df['intervention_binary'] = (df['intervention_type'] == 'Power Nap').astype(int)
df['occupation_enc'] = le.fit_transform(df['occupation'])

print("Dataset shape:", df.shape)
print(df.head())

# =============================
# 2. DEFINE FEATURES & TARGET
# =============================
features = [
    'age',
    'sleep_hours_previous_night',
    'intervention_duration_minutes',
    'alertness_score_before',
    'intervention_binary',
    'occupation_enc'
]
target = 'alertness_score_after'

X = df[features]
y = df[target]

# =============================
# 3. TRAIN / TEST SPLIT
# =============================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")

# =============================
# 4. FIT LINEAR REGRESSION
# =============================
model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel Coefficients:")
for feat, coef in zip(features, model.coef_):
    print(f"  {feat}: {coef:.4f}")
print(f"  Intercept: {model.intercept_:.4f}")

# =============================
# 5. EVALUATE MODEL
# =============================
y_pred_test  = model.predict(X_test)
y_pred_train = model.predict(X_train)

r2_train = r2_score(y_train, y_pred_train)
r2_test  = r2_score(y_test,  y_pred_test)
rmse     = np.sqrt(mean_squared_error(y_test, y_pred_test))

print(f"\nR² (train): {r2_train:.4f}")
print(f"R² (test):  {r2_test:.4f}")
print(f"RMSE:       {rmse:.4f}")

# =============================
# 6. SIMPLE LINEAR REGRESSION
#    (sleep hours → alertness)
# =============================
slope, intercept, r_value, p_value, std_err = stats.linregress(
    df['sleep_hours_previous_night'], df['alertness_score_after']
)
print(f"\nSimple LR — Sleep → Alertness:")
print(f"  slope={slope:.4f}, intercept={intercept:.4f}, r={r_value:.4f}, p={p_value:.4e}")

# =============================
# 7. VISUALIZATIONS
# =============================

# Actual vs Predicted
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred_test, alpha=0.5, color='steelblue', s=40)
mn, mx = y_test.min(), y_test.max()
plt.plot([mn, mx], [mn, mx], 'r--', linewidth=2)
plt.title(f'Actual vs Predicted Alertness Score (R² = {r2_test:.3f})', fontsize=13)
plt.xlabel('Actual'); plt.ylabel('Predicted')
plt.tight_layout(); plt.show()

# Residual Plot
residuals = y_test - y_pred_test
plt.figure(figsize=(8, 5))
plt.scatter(y_pred_test, residuals, alpha=0.5, color='steelblue', s=40)
plt.axhline(0, color='red', linestyle='--', linewidth=2)
plt.title('Residuals vs Fitted Values', fontsize=13)
plt.xlabel('Fitted Values'); plt.ylabel('Residuals')
plt.tight_layout(); plt.show()

# Coefficients Bar Chart
coef_df = pd.DataFrame({'Feature': features, 'Coefficient': model.coef_})
coef_df = coef_df.sort_values('Coefficient')
colors = ['#E8884F' if c < 0 else '#4F86C6' for c in coef_df['Coefficient']]

plt.figure(figsize=(9, 5))
plt.barh(coef_df['Feature'], coef_df['Coefficient'], color=colors)
plt.axvline(0, color='black', linewidth=0.8)
plt.title('Linear Regression Coefficients', fontsize=13)
plt.xlabel('Coefficient Value')
plt.tight_layout(); plt.show()

# Simple LR scatter with line
plt.figure(figsize=(8, 5))
for itype, color in [('Coffee', '#E8884F'), ('Power Nap', '#4F86C6')]:
    sub = df[df['intervention_type'] == itype]
    plt.scatter(sub['sleep_hours_previous_night'], sub['alertness_score_after'],
                color=color, alpha=0.45, label=itype, s=30)
xs = np.linspace(df['sleep_hours_previous_night'].min(), df['sleep_hours_previous_night'].max(), 100)
plt.plot(xs, slope * xs + intercept, 'k--', linewidth=2, label='Overall Trend')
plt.title('Sleep Hours vs Alertness After (with Regression Line)', fontsize=13)
plt.xlabel('Sleep Hours'); plt.ylabel('Alertness Score After'); plt.legend()
plt.tight_layout(); plt.show()

# =============================
# 8. INTERPRETATION
# =============================
print("\n=== INTERPRETATION ===")
print(f"R² = {r2_test:.3f}: The model explains {r2_test*100:.1f}% of variance in alertness scores on unseen data.")
print(f"RMSE = {rmse:.2f}: On average the model's prediction is off by ~{rmse:.1f} alertness points.")
print(f"Strongest predictor: alertness_score_before (coeff ≈ {model.coef_[3]:.3f})")
print(f"Intervention effect: Power Nap adds {model.coef_[4]:.2f} alertness points over Coffee, all else equal.")
print(f"Sleep effect: Each additional hour of prior sleep adds {model.coef_[1]:.3f} alertness points.")
