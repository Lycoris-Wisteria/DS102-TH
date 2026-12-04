import numpy as np
import pandas as pd
import os
import cv2 as cv
import time
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report

#Phân loại job dựa trên description
BASE_DIR = "Buoi4/dataset_adzuna"
LABEL = {
    "Data analyst": 0,
    "Data science": 1
}

def print_metrics(y_true, y_pred, average):
    print("Precision:", precision_score(y_true, y_pred, average="binary")) #dùng binary cho phân loại 2 lơp
    print("Recall:", recall_score(y_true, y_pred, average="binary"))
    print("F1 score:", f1_score(y_true, y_pred, average="binary"))

def get_data(split: str = "train"):
    split_dir = os.path.join(BASE_DIR, split)

    X = pd.read_csv(os.path.join(split_dir, "X.csv"))
    y = pd.read_csv(os.path.join(split_dir, "y.csv"))

    texts = X["description"]
    labels = y["search_keyword"].map(LABEL).to_numpy()
    
    return texts, labels 

t = time.time()
train_texts, train_labels = get_data("train")
test_texts, test_labels  = get_data("test")   
print(f"Load xong: {time.time() - t:.1f}s")

#Đưa mỗi description thành vector số
vectorizer =  TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
X_train = vectorizer.fit_transform(train_texts) #Học từ rồi chuyển thành số
y_train = train_labels
X_test = vectorizer.transform(test_texts) #Chỉ đổi các từ đã học trong tập train thành số
y_test = test_labels

model = LinearSVC(C=0.5, class_weight="balanced")
model.fit(X_train, y_train)
print(f"Train xong: {time.time() - t:.1f}s")

y_pred = model.predict(X_test)

print("\nSVM_sklearn:")
print_metrics(y_test, y_pred, average="macro")
