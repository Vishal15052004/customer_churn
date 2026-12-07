import pandas as pd
from sklearn.preprocessing import LabelEncoder,OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

#load the data
def get_processed_data():
    df=pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    data=df.copy()
    data['TotalCharges']=pd.to_numeric(data['TotalCharges'], errors='coerce')
    data.drop('customerID',axis=1,inplace=True)

    #target encoder
    label_encoder=LabelEncoder()
    data['Churn']=label_encoder.fit_transform(data['Churn'])

    #droping the features
    x=data.drop('Churn', axis=1)
    y=data['Churn']

    #spliting the data into test and train

    x_train, x_test, y_train, y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y) 

    numeric_cols= ['tenure','MonthlyCharges','TotalCharges']
    categorical_cols= x.select_dtypes (include='object').columns.tolist()

    # print(categorical_cols)

    #pipeline

    preprocessor=ColumnTransformer(transformers=[
        ('num_inputs_scale',Pipeline([
            ('impute',SimpleImputer(strategy='constant', fill_value=0)),
            ('scale', StandardScaler())
        ]),numeric_cols),
        ('cat_encoder', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols),
    ])

    x_train_transformed= preprocessor.fit_transform(x_train)
    x_test_transformed= preprocessor.transform(x_test)

    # print(f" x train transform {x_train_transformed}")
    # print(f" x test tansform {x_test_transformed}")

    return x_train_transformed, x_test_transformed, y_train, y_test, preprocessor