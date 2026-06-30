import pandas as pd
import numpy as np 
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split


df = pd.read_csv('covid_toy copy.csv')

X_train , X_test , Y_train , Y_test = train_test_split(df.iloc[:,0:5] , df.iloc[:,-1] , test_size=0.2)
# print(df.iloc[:,0:5])
# Fill the missing value in the Dataset
si = SimpleImputer()
X_train_fever = si.fit_transform(X_train[['fever']])
X_test_fever = si.fit_transform(X_test[['fever']])

# print(X_train_sample.shape)

# ordinalEncoder to give the order cough Column

oe = OneHotEncoder(categories=[['Mild','Strong']])

X_train_cough =  oe.fit_transform( X_train[['cough']])

X_test_cough = oe.fit_transform(X_test[['cough']])

ohe = OneHotEncoder(drop='first' , sparse_output=False)

X_train_gender_City = ohe.fit_transform(X_train[['city' , 'gender']]) 
# print(X_train_gender_City)

X_test_gender_City = ohe.fit_transform(X_train[['city' , 'gender']])

# print(X_test_gender_City)

X_tain_age = X_train.drop(columns = ['gender','fever','cough','city ']).values

X_test_age = X_test.drop(columns = ['gender','fever','cough','city ']).values

x_train_transformed = np.concatenate((X_tain_age , X_train_fever , X_train_gender_City , X_train_cough) , axis=1)

print(df.sample(3))