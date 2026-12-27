import numpy as np
from sklearn.linear_model import LinearRegression as SKLinearRegression

from assignment_1 import get_data
from linear_regression import LinearRegression

X_train, y_train = get_data("train")
X_test, y_test = get_data("test")

#mô hình LinearRegression
my_model = LinearRegression()
my_model.fit(X_train, y_train)
my_pred = my_model.predict(X_test)

# mô hình thư viện
sk_model = SKLinearRegression()
sk_model.fit(X_train, y_train)
sk_pred = sk_model.predict(X_test)

for name, pred in [("LinearRegression", my_pred), ("Scikit-learn", sk_pred)]:
    print(f"\n{name}:")
    for key, value in my_model.evaluate(y_test, pred).items():
        print(f"{key}: {value:.4f}")
