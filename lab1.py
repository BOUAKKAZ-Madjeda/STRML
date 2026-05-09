import pandas as pd
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import seaborn as sns
'''import plotly.express as px
import plotly.graph_objects as go'''

# Load the dataset
df = pd.read_csv('power_nap_vs_coffee_effectiveness_dataset.csv')

#import matplotlib.pyplot as plt
#df.head()
#print(df.head())
#print(df.tail())
#print(df.head)
#print(df.tail)

#print(df.dtypes)
#print(df.describe())

# Group by something (e.g., average alertness by intervention type)
avg_alertness = df.groupby('intervention_type')['alertness_score_after'].mean()
print("\nAverage alertness score after intervention:")
print(avg_alertness)

print("\nAverage age by productivity rating:")
df_age = df.groupby('productivity_rating')['age'].mean()
print(df_age)

'''print(df[10:20])
print(df.loc[10:20, ['age']])'''
'''#print(df.iloc[10:20][['age']]) 
print("df.iloc[:, -1]")'''

#Value counts: (how many of each category?)
df['occupation'].value_counts()
print("\nOccupation counts:")
print(df['occupation'].value_counts())

df['side_effects'].value_counts()
print("\nSide effects counts:")
print(df['side_effects'].value_counts())

