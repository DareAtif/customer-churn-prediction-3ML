from data_preprocessing import load_data, preprocess_data, split_data

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import precision_score, recall_score, roc_auc_score


data = load_data("../data/telecom_churn.csv")

data = preprocess_data(df)

X_train, X_test, y_train, y_test = split_data(df)


models = {

    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Random Forest": RandomForestClassifier(),

    "SVM": SVC(probability=True)

}


for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    prob = model.predict_proba(X_test)[:,1]

    precision = precision_score(y_test, pred)

    recall = recall_score(y_test, pred)

    roc = roc_auc_score(y_test, prob)

    print(f"\n{name}")
    print("Precision:", precision)
    print("Recall:", recall)
    print("ROC-AUC:", roc)
