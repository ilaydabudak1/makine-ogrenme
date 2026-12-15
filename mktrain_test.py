import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df=pd.read_csv("data.csv")
x=df[["Weight","Volume"]]
y=df["CO2"]

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)

model =LinearRegression()
model.fit(x_train,y_train)

y_pred = model.predict(x_test)
score = r2_score(y_test,y_pred)
print("r2:",score)

comparison=pd.DataFrame({"Gerçek C02":y_test,"Tahmini C02":y_pred})

print(comparison)