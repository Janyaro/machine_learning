import numpy as np;
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
df = pd.read_csv('wine_data.csv' , header=0 , usecols=[0,1,2])
df.columns=['class label' , 'alcohol' , 'malic acid']

sns.kdeplot(df['alcohol'])
plt.show()

x_train  , x_test, y_train, y_test = train_test_split(df.drop('class label',axis=1),df['class label'  ],test_size=0.3 , random_state=0) 

print(x_train.shape)
print(x_test.shape)

scaler = MinMaxScaler()
scaler.fit(x_train)

x_train_scaled =  scaler.transform(x_train)
x_test_scaled = scaler.transform(y_train)
