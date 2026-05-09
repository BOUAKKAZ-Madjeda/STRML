import pandas as pd

#1 LOAD DATASET
df = pd.read_csv("power_nap_vs_coffee_effectiveness_dataset.csv")

print("Original shape:", df.shape)
print(df.head())


#2 REPLACE PLACEHOLDERS
df.replace({
    "None": None,
    "N/A": None,
    "": None
}, inplace=True)


#3 CONVERT NUMERIC COLUMNS
num_cols = [
    "age",
    "sleep_hours_previous_night",
    "intervention_duration_minutes",
    "alertness_score_before",
    "alertness_score_after",
    "productivity_rating",
    "mood_rating"
]

for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")


#4 CLEAN TEXT COLUMNS
str_cols = df.select_dtypes(include="object").columns

df[str_cols] = df[str_cols].apply(
    lambda col: col.str.strip().str.lower()
)


#5 DROP MISSING CRITICAL DATA
df.dropna(subset=["participant_id", "age"], inplace=True)


#6 RESET INDEX
df.reset_index(drop=True, inplace=True)


#7 FEATURE ENGINEERING
# Main metric: improvement in alertness
df["alertness_gain"] = df["alertness_score_after"] - df["alertness_score_before"]


#8  ANALYSIS

print("\n=== CLEAN DATA SAMPLE ===")
print(df.head())

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== DATA TYPES ===")
print(df.dtypes)

print("\n=== SUMMARY STATISTICS ===")
print(df.describe())


#9 COMPARISON ANALYSIS

print("\n=== AVERAGE ALERTNESS GAIN BY INTERVENTION ===")
print(df.groupby("intervention_type")["alertness_gain"].mean())

print("\n=== AVERAGE PRODUCTIVITY BY INTERVENTION ===")
print(df.groupby("intervention_type")["productivity_rating"].mean())

print("\n=== AVERAGE MOOD BY INTERVENTION ===")
print(df.groupby("intervention_type")["mood_rating"].mean())


#10 OPTIONAL: BEST INTERVENTION
best = df.groupby("intervention_type")["alertness_gain"].mean()
print("\nBest intervention (by alertness gain):")
print(best.sort_values(ascending=False))