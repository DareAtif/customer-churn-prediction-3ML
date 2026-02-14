from data_preprocessing import load_data, preprocess_data, split_data

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

import joblib

# load data
data = load_data("D:\\customer-churn-prediction-3ML\\data\\telecom_churn.csv")

# preprocess
data = preprocess_data(data)

# split
X_train, X_test, y_train, y_test = split_data(df)

# train models

lr = LogisticRegression(max_iter=1000)
rf = RandomForestClassifier()
svm = SVC(probability=True)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)
svm.fit(X_train, y_train)

# save best model (Random Forest)
joblib.dump(rf, "../models/churn_model.pkl")

print("Model trained and saved successfully")
