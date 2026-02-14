import pandas as pd

def load_data(path):
    data = pd.read_csv(path)
    return data

def preprocess_data(data):
   

    # remove customerID
    if 'customerID' in data.columns:
        data.drop('customerID', axis=1, inplace=True)

    # convert categorical to numerical
    data = pd.get_dummies(data, drop_first=True)

    return data

def split_data(data):

    from sklearn.model_selection import train_test_split

    X = data.drop('Churn', axis=1)
    y = data['Churn']

    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )
