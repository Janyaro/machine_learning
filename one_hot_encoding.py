import pandas as pd;
import numpy as np;
from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import OrdinalEncoder
# from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv('cars.csv')

# new_df = df.iloc[: , 2:]
# print(df.sample(3))

X_train , X_test , Y_train , Y_test = train_test_split(df.iloc[: , 0:4] , df.iloc[: , -1] , test_size=0.3)
# print(X_train)

ohe = OneHotEncoder(sparse_output=False)

Xtrain_new = ohe.fit_transform(X_train[['fuel' , 'owner']])
Xtest_new = ohe.transform(X_test[['fuel' , 'owner']])
# print(Xtrain_new)

Xtrain_final = np.hstack((X_train[['brand','km_driven']].values , Xtrain_new))


Xtest_final = np.hstack((X_test[['brand','km_driven']].values , Xtest_new))
print(Xtest_final)

# oe = OrdinalEncoder(categories=[['Poor' , 'Average' , "Good"] , ['School','UG' , 'PG']])
# oe.fit(X_train)

# X_train = oe.transform(X_train)
# X_test = oe.transform(X_test)

# le = LabelEncoder()


# le.fit(Y_train)

# Y_train = le.transform(Y_train)
# Y_test = le.transform(Y_test)

# print(Y_train)