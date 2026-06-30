import pandas as pd
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv('Scaling/ordinalEncoding_technique/cars.csv')
print(df.sample(2))

counts = df['brand'].value_counts()
threshold = 100

repl = counts[counts <= threshold]
print(repl)
pd.get_dummies(df['brand'].replace(repl , 'uncommon'))
print(counts)


