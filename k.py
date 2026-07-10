import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
import sklearn 
#import the dataset
Dataset=pd.read_csv(r"C:\Users\KARISHMA\Desktop\SEMESTER\SEMESTER 3\BML\EXPERIMENT 1.csv")
df=pd.DataFrame(Dataset)
print(df)
print('--------------------')
#independent 
x=df.iloc[:,:-1].values
print(x)
print('--------------------')
#dependent
y=df.iloc[:,-1].values
print(y)
print('--------------------')
#checking the missing values
a=df.isnull().sum()
print(a)
print('--------------------')
#handling the missing values
from sklearn.impute import SimpleImputer
impute=SimpleImputer(missing_values=np.nan,strategy='most_frequent')
x=impute.fit_transform(x)
print(x)
print('--------------------')
#converting text values into numerical values
from sklearn.compose import ColumnTransformer 
from sklearn.preprocessing import OneHotEncoder
b=ColumnTransformer(transformers=[('encoder',OneHotEncoder(sparse_output=False),[0])],remainder='passthrough')
x=b.fit_transform(x)
print(x)
print('--------------------')
#split the dataset
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.4,random_state=1)
print(x_train)
print('--------------------')
print(x_test)
print('--------------------')
print(y_train)
print('--------------------')
print(y_test)
print('--------------------')
#feature scaling
from sklearn.preprocessing import StandardScaler
sta=StandardScaler()
x_train[:,2:]=sta.fit_transform(x_train[:,2:])
x_test[:,2:]=sta.transform(x_test[:,2:])
print(x_train[:,2:])
print('--------------------')
print(x_test[:,2:])