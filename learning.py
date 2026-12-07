import pandas as pd
import numpy as np

df=pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

data=df.copy()




# print((data['TotalCharges'] == ' ').sum())

data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
data['TotalCharges'] = data['TotalCharges'].fillna(0)
data.drop('customerID',axis=1,inplace=True)
# print(data)

data['Churn']=data['Churn'].replace({'Yes':1,'No':0})

# print(data['Churn'].value_counts())

import matplotlib.pyplot as plt

# labels =['InternetService','Contract','PaymentMethod']
# for label in labels:
#     plt.lineplot (data[label],data['Churn']),
#     plt.show()

# # Categorical features vs Churn relationship
# for col in ['Contract', 'InternetService', 'PaymentMethod']:
#     print(f"--- {col} ---")
#     print(data.groupby(col)['Churn'].mean())
#     print()

# plt.plot(data['InternetService'],data['Churn'])
# plt.show()

# churn_by_internet = data.groupby('InternetService')['Churn'].mean()
# churn_by_internet.plot()
# plt.title('Churn Rate by Internet Service')
# plt.ylabel('Churn Rate')
# plt.xticks(rotation=0)
# plt.show()

# counts = pd.crosstab(data['InternetService'], data['Churn'])
# print(counts)
# counts.plot(kind='bar')
# plt.title('Churn Count by Internet Service')
# plt.xlabel('Internet Service')
# plt.ylabel('Number of Customers')
# plt.xticks(rotation=0)
# plt.legend(title='Churn', labels=['No (0)', 'Yes (1)'])
# plt.show()

# print(data.select_dtypes(include='object').columns.tolist())

# print(data['Churn'])
# data['Churn']=data['Churn'].astype(int)
# # print(data['Churn'])

# # --- Binary columns (Yes/No) ---
# binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
# for col in binary_cols:
#     data[col] = data[col].map({'Yes': 1, 'No': 0})

# # --- Special binary (gender) ---
# data['gender'] = data['gender'].map({'Male': 1, 'Female': 0})

# # --- Multi-category columns -> one-hot encoding ---
# multi_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
#               'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
#               'Contract', 'PaymentMethod']

# data = pd.get_dummies(data, columns=multi_cols, drop_first=True)

# # --- Verify ---
# print(data.dtypes)
# print("\nShape after encoding:", data.shape)

numer_cols= ['tenure','MonthlyCharges','TotalCharges']
categorical_cols= data.select_dtypes (include='object').columns.tolist()

print(df.shape)
