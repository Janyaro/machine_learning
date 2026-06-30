import numpy as np;
import pandas as pd;
import matplotlib.pyplot as plt;
import seaborn as sns;
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

df = pd.read_csv('Social_Network_Ads.csv')
df = df.iloc[: , 2:]
# print(df.sample(3))

# x_train , X_test , y_train , y_test = train_test_split(df.drop('Purchased' , axis=1) , df['Purchased'] , test_size=0.3 , random_state=0)

# print(x_train.shape)
# print(X_test.shape)

# scaler = StandardScaler()

# scaler.fit(x_train)
# x_train_scaled = scaler.transform(x_train)
# x_test_scaled = scaler.transform(X_test)

# lr_scaled = LogisticRegression()

# lr_scaled.fit(x_train_scaled , y_train)
