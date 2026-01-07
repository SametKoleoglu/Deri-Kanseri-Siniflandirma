import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    ConfusionMatrixDisplay,
)
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier


def load_images_from_folder(folder, label):
    X = []
    y = []

    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (128, 128))

        # HOG:
        fd, hog_image = hog(
            img,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            visualize=True,
        )

        X.append(fd)
        y.append(label)

    return np.array(X), np.array(y)


BASE_PATH = "./data/train/"

benign_folder = os.path.join(BASE_PATH, "benign")
melignant_folder = os.path.join(BASE_PATH, "malignant")
print("Loading datasets...")

X_benign, y_benign = load_images_from_folder(benign_folder, 0)
X_melignant, y_melignant = load_images_from_folder(melignant_folder, 1)

X = np.vstack((X_benign, X_melignant))
y = np.hstack((y_benign, y_melignant))

print("Total Example Count ->", X.shape)


sample_images = []
sample_labels = []

benign_files = os.listdir(benign_folder)[:3]
melignant_files = os.listdir(melignant_folder)[:3]

for img_name in benign_files:
    img = cv2.imread(os.path.join(benign_folder, img_name))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (128, 128))
    sample_images.append(img)
    sample_labels.append("Benign")
    
for img_name in melignant_files:
    img = cv2.imread(os.path.join(melignant_folder, img_name))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (128, 128))
    sample_images.append(img)
    sample_labels.append("Melignant")
    
    
plt.figure(figsize=(12, 6))
for i in range(6):
    plt.subplot(2,3,i+1)
    plt.imshow(sample_images[i], cmap="gray")
    plt.title(sample_labels[i])
    plt.axis("off")
plt.tight_layout()
plt.show()


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=22,stratify=y) # stratify=y :  sınıf oranlarının bozulmamasını sağlar !

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Logistic Regression
lr = LogisticRegression(solver="liblinear", random_state=22)
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

# print("Logistic Regression")
# print("Accuracy Score ->", accuracy_score(y_test, y_pred))
# print("Confusion Matrix ->\n", confusion_matrix(y_test, y_pred))
# print("F1 Score ->", f1_score(y_test, y_pred))
# print("Precision Score ->", precision_score(y_test, y_pred))
# print("Recall Score ->", recall_score(y_test, y_pred))

# print("------------------------")
# print("KNN")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

# print("Accuracy Score ->", accuracy_score(y_test, y_pred))
# print("Confusion Matrix ->\n", confusion_matrix(y_test, y_pred))
# print("F1 Score ->", f1_score(y_test, y_pred))
# print("Precision Score ->", precision_score(y_test, y_pred))
# print("Recall Score ->", recall_score(y_test, y_pred))


def evaluate_model(model, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    
    # print("------------------------")
    # print(model)
    # print("Accuracy Score ->", acc)
    # print("F1 Score ->", f1)
    # print("Precision Score ->", precision)
    # print("Recall Score ->", recall)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Benign", "Melignant"])
    disp.plot()
    plt.show()
    
    return [acc, f1, precision, recall]
    
log_reg_result = evaluate_model("Logistic Regression", y_test, y_pred)
knn_result = evaluate_model("KNN", y_test, y_pred)



comparison_df = pd.DataFrame(
    [log_reg_result, knn_result],
    columns = ["Accuracy", "F1", "Precision", "Recall"],
    index = ["Logistic Regression", "KNN"]
)
print(comparison_df)