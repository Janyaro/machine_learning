import pandas as pd
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder , OrdinalEncoder 


df = pd.read_csv('covid_toy.csv')
# print(df)

X_train , X_test , Y_train , Y_test = train_test_split(df.iloc[: , 0:5] , df.iloc[: ,-1] , test_size=0.2)

transformer = ColumnTransformer(transformers=
    [
    ('tc1' ,SimpleImputer() , ['fever'] ),
    ('tc2' , OrdinalEncoder(categories=[['Mild' ,'Strong']]) , ['cough'] ),
    ('tc3' , OneHotEncoder(sparse_output=False , drop='first'),['gender','city' ] )
    ] , remainder='passthrough')

X_train_transform =  transformer.fit_transform(X_train)
print(X_train_transform)
# print(df.iloc[: , 0:4].sample(3))
# print(X_train)