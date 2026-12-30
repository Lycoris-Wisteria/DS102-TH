from assignment_1 import get_data
from linear_regression import LinearRegression

X_train, y_train = get_data("train")
X_test, y_test = get_data("test")

# chuẩn hóa theo mean, std của train
mean = X_train.mean()
std = X_train.std(ddof=0).replace(0, 1)
X_train_std = (X_train - mean) / std
X_test_std = (X_test - mean) / std

for name, Xtrain, Xtest in [("Dữ liệu gốc", X_train, X_test),
                            ("Dữ liệu chuẩn hóa", X_train_std, X_test_std)]:
    model = LinearRegression()
    model.fit(Xtrain, y_train)
    
    metrics = model.evaluate(y_test, model.predict(Xtest))
    print(f"\n{name}:")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")