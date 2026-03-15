import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 

df=pd.read_csv("Employee.csv")
print(df.head())
print(df.shape)
df.info()
df.describe().T
cat_col=[col for col in df.columns 
         if df[col].dtype=='object']
print("Categorical columns:",cat_col)
df[cat_col].nunique().T
print(df.duplicated().sum())
df.drop_duplicates(inplace=True)

sns.histplot(df['Department'], kde=True)
plt.title("Department Name")
plt.show()

sns.countplot(x='Education', data=df)
plt.show()

sns.scatterplot(x='Age', y='EmployeeCount', data=df)
plt.show()

sns.scatterplot(x='DailyRate', y='JobRole', data=df)
plt.show()

sns.scatterplot(x='Age', y='Gender', data=df)
plt.show()

plt.figure(figsize=(30,35))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.show()

sns.histplot(df['Age'], kde=True, bins=30)
plt.title(" Employe Data")
plt.xlabel("DailyRaet")
plt.ylabel("JobRole")
plt.show()

sns.histplot(df['Education'], kde=True, bins=30)
plt.title("Employee Data")
plt.xlabel("Education ")
plt.ylabel("EducationField")
plt.show()

sns.histplot(df['Education'], kde=True, bins=30)
plt.title("Employee Data")
plt.xlabel("HourlyRate")
plt.ylabel("JobLevel")
plt.show()

sns.scatterplot(x='Age', y='Gender', data=df)
plt.title("Age vs Gender")
plt.show()


sns.scatterplot(x='JobRole', y='MonthlyIncome', data=df)
plt.title("JobRole vs MonthlyIncome")
plt.show()

sns.scatterplot(x='Gender', y='MaritalStatus', data=df)
plt.title("Gendar vs MaritalStatus")
plt.show()

sns.scatterplot(x='PerformanceRating', y='StandardHours', data=df)
plt.title("PerformanceRating vs StandardHours")
plt.show()

sns.boxplot(x='Gender', y='MaritalStatus', data=df)
plt.title("Gender vs MaritalStatus")
plt.show()

sns.boxplot(x='JobRole', y='MonthlyIncome', data=df)
plt.title("JobRole vs MonthlyIncome")
plt.show()

plt.figure(figsize=(40,50))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

sns.pairplot(df[['EmployeeNumber','EnvironmentSatisfaction','Gender','HourlyRate']])
plt.show()

sns.pairplot(df[['JobLevel','JobRole','JobSatisfaction']])
plt.show()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("Employee.csv")

df['OverTime'] = df['OverTime'].map({'Yes':1, 'No':0})

df = pd.get_dummies(df, drop_first=True)

X = df.drop('OverTime', axis=1)
y = df['OverTime']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

plt.scatter(y_test, y_pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.show()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df=pd.read_csv("Employee.csv")

df['OverTime'] = df['OverTime'].map({'Yes':1,'No':0})
df['Attrition'] = df['Attrition'].map({'Yes':1,'No':0})

print(df.isnull().sum())

df = df.drop(['EmployeeNumber','EmployeeCount','StandardHours'], axis=1)

df = pd.get_dummies(df, drop_first=True)

X = df.drop('Attrition', axis=1)
y = df['Attrition']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred).T

sns.heatmap(cm, annot=True, fmt='d')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

print(classification_report(y_test, y_pred))

report = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).T
print(report)

print("Accuracy:", accuracy_score(y_test, y_pred))

report = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).T
print("\nClassification Report Table\n")
print(report)
