import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# 1. Load dataset
df = pd.read_csv("power_nap_vs_coffee_effectiveness_dataset.csv") #show the 5 first rows 
print("First rows:")
print(df.head())

# 2. Basic info #number of rows and columns and types of each column
print("\nInfo:")
print(df.info())

# 3. Descriptive statistics 
# #gives the mean, min/max, std, Q1,Q2,Q3 for each numeric column
print("\nDescription:")
print(df.describe())

# 4. Probability
prob_coffee = (df["intervention_type"] == "coffee").mean() 
#if each column is coffee, it will be 1, otherwise 0. So the mean gives the probability of coffee
print("\nProbability of coffee:", prob_coffee)
#the percentage of people who had a good mood (mood_rating > 7)
prob_good_mood = (df["mood_rating"] > 7).mean()
print("Probability mood > 7:", prob_good_mood)

# 5. Conditional Probability
prob_nap_mood = df[df["intervention_type"]=="nap"]["mood_rating"].gt(7).mean()
#we filter the dataset to only include rows where the intervention type is "nap", then we check how many of those have a mood rating greater than 7, 
#and take the mean to get the probability
print("P(mood>7 | nap):", prob_nap_mood)
#we filter the dataset to only include rows where the intervention type is "coffee", then we check how many of those have a mood rating greater than 7,
#and take the mean to get the probability
prob_coffee_mood = df[df["intervention_type"]=="coffee"]["mood_rating"].gt(7).mean()
print("P(mood>7 | coffee):", prob_coffee_mood)

# 6. Distribution
plt.hist(df["alertness_score_after"])
#we create a histogram of the "alertness_score_after" column to visualize its distribution. 
#The x-axis represents the alertness scores, while the y-axis represents the frequency of each score. 
#This helps us understand how the alertness scores are distributed across the dataset.
plt.title("Distribution of Alertness After")
#The title "Distribution of Alertness After" is added to the histogram to provide context and clarify what the plot represents.
plt.show()
#we create a boxplot to compare the distribution of "alertness_score_after" between the two intervention types (coffee and nap).

# 7. Mean & Std
mean = df["alertness_score_after"].mean()
#we calculate the mean (average) of the "alertness_score_after" column to understand the central tendency of the alertness scores after the interventions.
std = df["alertness_score_after"].std()
#we calculate the standard deviation of the "alertness_score_after" column to understand the variability or spread of the alertness scores after the interventions.

print("\nMean:", mean)
print("Std:", std)

print("\nMean by group:")
print(df.groupby("intervention_type")["alertness_score_after"].mean())

# 8. Z-score
df["z_score"] = stats.zscore(df["alertness_score_after"])
#we calculate the z-score for each value in the "alertness_score_after" column using the stats.zscore function from the scipy library.

# 9. CLT
sample_means = []
for i in range(100):
    sample = df["alertness_score_after"].sample(30)
    sample_means.append(sample.mean())
#we create an empty list called sample_means to store the means of our samples. We then run a loop 100 times, 
#where in each iteration we take a random sample of 30 values from the "alertness_score_after" column and calculate its mean,
#which is then appended to the sample_means list.
plt.hist(sample_means)
plt.title("CLT Distribution")
plt.show()
#we create a histogram of the sample means to visualize the distribution of the sample means.
# 10. Confidence Interval
n = len(df)
ci_low = mean - 1.96 * (std/np.sqrt(n))
ci_high = mean + 1.96 * (std/np.sqrt(n))
print("\nConfidence Interval:", (ci_low, ci_high))

# 11. t-test
coffee = df[df["intervention_type"]=="coffee"]["alertness_score_after"]
nap = df[df["intervention_type"]=="nap"]["alertness_score_after"]

t_stat, p_value = stats.ttest_ind(coffee, nap)

print("\nt-stat:", t_stat)
print("p-value:", p_value)

if p_value < 0.05:
    print("Result: Reject H0 → Difference exists")
else:
    print("Result: No significant difference")

# 12. Chi-square
table = pd.crosstab(df["intervention_type"], df["mood_rating"] > 7)
chi2, p, dof, expected = stats.chi2_contingency(table)

print("\nChi2:", chi2)
print("p-value:", p)

# 13. Visualization
sns.boxplot(x="intervention_type", y="alertness_score_after", data=df)
plt.title("Coffee vs Nap")
plt.show()