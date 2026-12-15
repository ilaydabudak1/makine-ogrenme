import pandas as pd
import numpy as np
from sklearn import linear_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler

df=pd.read_csv("data.csv")
X= df[["Weight","Volume"]]
y=df["CO2"]

regr = linear_model.LinearRegression()
regr.fit(X,y)

new_data = pd.DataFrame([[2300,1300]] , columns =["Weight" , "Volume"])
result = regr.predict(new_data)
print(result)

df = pd.read_csv("data.csv")
X = df[["Weight","Volume"]]
y=df["CO2"]

regr = linear_model.LinearRegression()
regr.fit(X,y)

new_data = pd.DataFrame([[2300,1300]],columns=["Weight","Volume"])

result = regr.predict(new_data)
print(result)
print(f"Intercept(b0):{regr.intercept_}")
print(f"Coefficients(b1,b2):{regr.coef_}")

notes = np.array([[50],[60],[70],[80],[90]])
scaler =MinMaxScaler()
result = scaler.fit_transform(notes)
print(result)


data = {
"Height":[160,170,180,190],
"Weight":[60,70,80,90]
}

dataf=pd.DataFrame(data)
scaler=StandardScaler()
result=scaler.fit_transform(dataf)
print(pd.DataFrame(result,columns=["Height","Weight"]))



scale=StandardScaler()
df=pd.read_csv("data2.csv")
X=df[["Weight","Volume"]]
y=df["CO2"]
scaledX=scale.fit_transform(X)

regr=linear_model.LinearRegression()
regr.fit(scaledX,y)

new_data=pd.DataFrame([[2300,1.3]],columns=["Weight","Volume"])
scaled =scale.transform(new_data)
result = regr.predict(scaled)
print(result)
