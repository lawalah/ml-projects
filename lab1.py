#1.Setup & Dataset Loading 
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

#Load dataset
url = "https://raw.githubuserontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

columns = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"]

df = pd.read_csv(url, names=columns)

#Quick view
print(df.shape)
print(df.head())
print(df.info())

#2. Initial Inspection & Summary
print(df.describe()) #check missing values
print(df.isnull().sum()) #check duplicates
print(df.duplicate().sum()) #check duplicates

#Discussion Points
# - No null values, but 0 values in features like Glucose, BloodPressure, SKinThickness, Insulin, BMI are unrealistic (should be treated a missing)
# - Check distribution of target (Outcome)

sns.countplot(x="Outcme", data=df)
plt.show()

#3. Handling Missing / Invalid Values
cols_with_missing = ["Glucose","BloodPressure","SKinThickness","Insulin","BMI"]
df[cols_with_missing] = df[cols_with_missing].replace(0, np, nan)

print(df.isnull().sum())

#Impute missing values
for col in cols_with_missing:
    df[col].fillna(df[col].median(), implace=True)

for col in cols_with_missing:
    df[col] = df[col].fillna(df[col].median())

#4. Data Cleaning Techniques

#Drop duplicates
df.drop_duplicates(inplace=True)

#Outlier detection using IQR
Q1 = df.quantile(0.25)
Q3 = df.quantile(0.75)
IQR = Q3 - Q1
df = df[~((df<(Q1 - 1.5*IQR))|(df>(Q3+1.5 * IQR))).any(axis=1)]

#Convert types
df["Pregnancies"] = df["Pregnancies"].astype(int)
df["Age"] = df["Age"].astype(int)

#Patients older than 40
#filtering
df_over40 = df[df["Age"]>40]

#feature creation
#BMI Creation
df["BMI_Category"] = pd.cut(df["BMI"], bins=[0,18.5,25,30,100], labels = ["Underweight", "Normal", "Overweight", "Obese"])

#column operations
#Select subset of features
features = df[["Glucose","BloodPressure","BMI","Age"]]

#sorting
df.sort_values(by="Glucose", ascending=False).head()