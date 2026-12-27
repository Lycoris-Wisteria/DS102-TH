import os
import numpy as np
import pandas as pd
from linear_regression import LinearRegression

#dự đoán lương trung bình của job (dự đoán theo log vì không cùng mệnh giá tiền)
BASE_DIR = "Buoi3/dataset_adzuna"

def get_data(split: str = "train"):
    split_dir = os.path.join(BASE_DIR, split)

    X = pd.read_csv(os.path.join(split_dir, "X.csv"))
    y = pd.read_csv(os.path.join(split_dir, "y.csv"))

    y = y["log_salary"].to_numpy()

    return X, y

X_train, y_train = get_data("train")
X_test, y_test = get_data("test")

if __name__ == "__main__":
    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\nLinear Regression:")
    metrics = model.evaluate(y_test, y_pred)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}" )
