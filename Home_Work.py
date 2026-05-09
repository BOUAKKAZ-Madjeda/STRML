import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# Load the dataset
df = pd.read_csv('power_nap_vs_coffee_effectiveness_dataset.csv')

# 1. Select a specific column
ages = df['age']
print("Ages column:")
#print the 5 first rows of the ages column
print(ages.head())

# 2. Calculate mean of a column
mean_age = df['age'].mean()
print(f"Mean age: {mean_age:.2f}")

# 3. Filter data (e.g., only coffee drinkers)
coffee_only = df[df['intervention_type'] == 'Coffee']
print("\nCoffee drinkers:")
#print the 5 first rows of the coffee_only dataframe
print(coffee_only.head())

# 4. Group by something (e.g., average alertness by intervention type)
avg_alertness = df.groupby('intervention_type')['alertness_score_after'].mean()
print("\nAverage alertness score after intervention:")
print(avg_alertness)

# 5. Create a new column (e.g., alertness improvement)
df['alertness_improvement'] = df['alertness_score_after'] - df['alertness_score_before']
print("\nData with new 'alertness_improvement' column:")
print(df.head())

# 6. Value counts (how many of each category?)
df['occupation'].value_counts()
print("\nOccupation counts:")
print(df['occupation'].value_counts())

df['side_effects'].value_counts()
print("\nSide effects counts:")
print(df['side_effects'].value_counts())


# Example: Histogram of ages
plt.figure(figsize=(10, 6))
plt.hist(df['age'], bins=20, edgecolor='black')
plt.title('Distribution of Participant Ages')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.show()

# Example: Bar chart of occupations
occupation_counts = df['occupation'].value_counts()
plt.figure(figsize=(10, 6))
plt.bar(occupation_counts.index, occupation_counts.values)
plt.title('Number of Participants by Occupation')
plt.xlabel('Occupation')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.show()

# Example: Scatter plot (sleep vs alertness after)
plt.figure(figsize=(10, 6))
plt.scatter(df['sleep_hours_previous_night'], df['alertness_score_after'], alpha=0.5)
plt.title('Sleep Hours vs Alertness After Intervention')
plt.xlabel('Sleep Hours')
plt.ylabel('Alertness Score After')
plt.show()


# Set a nice style
sns.set_style("whitegrid")

# Example: Boxplot comparing interventions
plt.figure(figsize=(10, 6))
sns.boxplot(x='intervention_type', y='alertness_score_after', data=df)
plt.title('Alertness After: Coffee vs Power Nap')
plt.show()

# Example: Violin plot (shows distribution shape)
plt.figure(figsize=(10, 6))
sns.violinplot(x='intervention_type', y='alertness_improvement', data=df)
plt.title('Alertness Improvement by Intervention Type')
plt.show()

# Example: Heatmap of correlations
# Select only numerical columns
numerical_df = df.select_dtypes(include=[np.number])
plt.figure(figsize=(12, 10))
sns.heatmap(numerical_df.corr(), annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Matrix of Numerical Variables')
plt.show()

# Example: Pairplot (shows all relationships)
sns.pairplot(df, hue='intervention_type', vars=['age', 'sleep_hours_previous_night', 
                                                'alertness_score_before', 'alertness_score_after', 
                                                'productivity_rating', 'mood_rating'])
plt.show()



# Example: Interactive scatter plot
fig = px.scatter(df, x='sleep_hours_previous_night', y='alertness_score_after', 
                 color='intervention_type', hover_data=['participant_id', 'age'],
                 title='Sleep vs Alertness by Intervention Type')
fig.show()

# Example: Interactive bar chart (average alertness by occupation and intervention)
avg_data = df.groupby(['occupation', 'intervention_type'])['alertness_score_after'].mean().reset_index()
fig = px.bar(avg_data, x='occupation', y='alertness_score_after', 
             color='intervention_type', barmode='group',
             title='Average Alertness by Occupation and Intervention')
fig.show()

# Example: Interactive histogram
fig = px.histogram(df, x='age', color='intervention_type', nbins=20,
                   title='Age Distribution by Intervention Type')
fig.show()

# Example: 3D scatter plot
fig = px.scatter_3d(df, x='age', y='sleep_hours_previous_night', z='alertness_score_after',
                     color='intervention_type', symbol='occupation',
                     title='3D View: Age, Sleep, and Alertness')
fig.show()