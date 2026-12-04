import os
import numpy as np
import pandas as pd
import cv2 as cv
import time

from svm import SVM
from sklearn.feature_extraction.text import TfidfVectorizer

#Phân loại job dựa trên description
BASE_DIR = "Buoi4/dataset_adzuna"
LABEL = {
    "Data analyst": -1,
    "Data science": 1
}

def get_data(split: str = "train"):
    split_dir = os.path.join(BASE_DIR, split)

    X = pd.read_csv(os.path.join(split_dir, "X.csv"))
    y = pd.read_csv(os.path.join(split_dir, "y.csv"))

    texts = X["description"]
    labels = y["search_keyword"].map(LABEL).to_numpy()
    
    return texts, labels                  

if __name__ == "__main__":
    t = time.time()
    train_texts, train_labels = get_data("train")
    test_texts, test_labels  = get_data("test")   
    print(f"Load xong: {time.time() - t:.1f}s")

    #Đưa mỗi description thành vector số
    vectorizer =  TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
    X_train = vectorizer.fit_transform(train_texts).toarray() #Học từ rồi chuyển thành số
    y_train = train_labels
    X_test = vectorizer.transform(test_texts).toarray() #Chỉ đổi các từ đã học trong tập train thành số
    y_test = test_labels

    model = SVM(C = 1.0, epochs = 100, learning_rate = 0.1) 
    
    t = time.time()
    model.fit(X_train, y_train)
    print(f"Train xong: {time.time() - t:.1f}s")

    print("\nSVM:")
    metrics = model.evaluate(X_test, y_test)
    for key, value in metrics.items():
        print(f"{key}: {value}" )


