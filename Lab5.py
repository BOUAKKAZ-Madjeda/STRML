import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("power_nap_vs_coffee_effectiveness_dataset.csv")

# =========================
# BASIC INFO
# =========================
print("SHAPE:", df.shape)
print("\nINFO:")
print(df.info())
print("\nDESCRIPTION:")
print(df.describe())
print("\nMISSING VALUES:")
print(df.isnull().sum())

# =========================
# CLEAN DATA (remove heavy missing columns)
# =========================
df = df[[col for col in df.columns if df[col].isnull().mean() < 0.3]]

# =========================
# SPLIT NUMERICAL / CATEGORICAL
# =========================
df_num = df.select_dtypes(include=["int64", "float64"])
df_cat = df.select_dtypes(include=["object"])

# =========================
# PLOTS SETTINGS
# =========================
plt.style.use("bmh")

# =========================
# NUMERICAL DISTRIBUTIONS
# =========================
df_num.hist(figsize=(12, 10), bins=30)
plt.suptitle("Numerical Distributions")
plt.show()

# =========================
# CORRELATION MATRIX
# =========================
plt.figure(figsize=(10,6))
sns.heatmap(df_num.corr(), cmap="coolwarm", annot=False)
plt.title("Correlation Matrix")
plt.show()

# =========================
# TARGET COLUMN (CHANGE IF NEEDED)
# =========================
target = "effectiveness"

if target not in df.columns:
    print("\n⚠️ Target column not found. Available columns:")
    print(df.columns)
else:

    # =========================
    # TARGET DISTRIBUTION
    # =========================
    plt.figure(figsize=(8,5))
    sns.histplot(df[target], kde=True, bins=30)
    plt.title("Target Distribution")
    plt.show()

    # =========================
    # CORRELATION WITH TARGET
    # =========================
    if target in df_num.columns:
        corr = df_num.corr()[target].sort_values(ascending=False)
        print("\nCorrelation with target:\n", corr)

        # =========================
        # TOP FEATURES VS TARGET
        # =========================
        top_features = corr.index[1:6]

        for col in top_features:
            plt.figure()
            sns.scatterplot(x=df[col], y=df[target])
            plt.title(f"{col} vs {target}")
            plt.show()



