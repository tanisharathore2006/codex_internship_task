import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error,r2_score


#load the dataset

df=pd.read_csv("sample_101_House_Price_India.csv")
print(df.head())

#Encode "lot_area_renov" to numeric uding label encoder used to show any field in integer

le=LabelEncoder()
df["lotareaindex"] = le.fit_transform(df["lot_area_renov"])

#print(df.head())
#define feature and target dependent and independent variable

x=df[['Date','number of bedrooms','number of bathrooms','lot_area_renov']]
y=df[['Price']] 

#split the dataset taking dataset to train the model splitting x and y astraining and testing
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

#train the linear model training the model to predict the values
model = LinearRegression()
model.fit(x_train,y_train)
#print("modeltrained")


#prediction making y_test as actual and y_pred as predicted value

y_pred=model.predict(x_test)

#compare the actual and predicted value
#compare = pd.DataFrame({
 #   'Actual': y_test.values.ravel(),
  #  'Prediction': y_pred.astype(int).ravel()
#})



#print ("\nActual vs Predicition:\n",compare.head())

newlotarea = 4000
newlotarea_index = le.transform([newlotarea])[0]

new_data = [[42491,4,2.50,37]]
predict = model.predict(new_data)
print(f"Predicted rent based on this new datais {predict}")

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n Model Evaluation Results:")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R² Score: {r2:.2f}")