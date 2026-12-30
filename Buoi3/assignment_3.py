import numpy as np
from assignment_1 import get_data
from linear_regression import LinearRegression

X_train, y_train = get_data("train")
X_test, y_test = get_data("test")

#chọn các cột làm rank của ma trận tăng lên
def independent_columns(X):
    keep = []
    M = np.ones((len(X), 1))          # cột bias
    for col in X.columns:
        candidate = np.column_stack([M, X[col]])
        if np.linalg.matrix_rank(candidate) > M.shape[1]:
            keep.append(col)
            M = candidate
    return keep

keep = independent_columns(X_train)
removed = [c for c in X_train.columns if c not in keep]
print(f"\nSố cột: {X_train.shape[1]} -> {len(keep)}")
print("Cột bị bỏ:", removed)

for name, Xtrain, Xtest in [("Dữ liệu gốc", X_train, X_test),
                       ("Sau khi bỏ cột", X_train[keep], X_test[keep])]:
    model = LinearRegression()
    model.fit(Xtrain, y_train)
    
    metrics = model.evaluate(y_test, model.predict(Xtest))
    print(f"\n{name}:")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
