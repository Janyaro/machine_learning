import pandas as pd

import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import OneHotEncoder;

df = pd.read_csv('Scaling\ordinalEncoding_technique\cars.csv')

# print(df.sample(2))

print(df.sample(3))

# print(df['brand'].value_counts())

# print(df['owner'].value_counts())

# print( pd.get_dummies(df , columns=['fuel' , 'owner'] , drop_first=True))


X_train , X_test , Y_train , Y_test = train_test_split(df.iloc[: , 0:4] , df.iloc[:,-1 ], test_size=0.3)
# # print(X_train)


 
# ohe = OneHotEncoder(sparse_output=False)

# X_train_new = ohe.fit_transform(X_train[['fuel','owner']])

# X_test_new = ohe.transform(X_test[['fuel','owner']])

# # Combine numeric features with encoded features for TRAIN data

# X_train_final = np.hstack((X_train[['brand','km_driven']].values, X_train_new))

# # Combine numeric features with encoded features for TEST data

# X_test_final = np.hstack((X_test[['brand','km_driven']].values, X_test_new))

# print(X_train_final)