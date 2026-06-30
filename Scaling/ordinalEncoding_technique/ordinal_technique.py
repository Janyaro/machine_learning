import pandas as pd;
import numpy as np;
from sklearn.model_selection import train_test_split;
from sklearn.preprocessing import OrdinalEncoder;
from sklearn.preprocessing import LabelEncoder;

df = pd.read_csv('Scaling/ordinalEncoding_technique/customer.csv')

newdf = df.iloc[: , 2:]
# print(newdf.sample(3))

X_train , X_test , Y_train , Y_test = train_test_split(newdf.iloc[:,0:2] , newdf.iloc[:,-1] , test_size=0.2 )
# print(newdf.iloc[:,0:2])
print(X_train)

oe = OrdinalEncoder(categories=[['Poor','Average','Good'],['School','UG','PG']])

oe.fit(X_train)

X_train = oe.transform(X_train)
X_test = oe.transform(X_test)

le = LabelEncoder()

le.fit(Y_train)

Y_train= le.transform(Y_train)
Y_test = le.transform(Y_test)

# print(Y_train)
print(X_train)

