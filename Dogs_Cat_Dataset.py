import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

# ---------- CONFIG ----------
DATA_DIR = "dataset"          # folder containing "cats" and "dogs" subfolders
IMG_SIZE = 64                 # all images resized to 64x64
TEST_SIZE = 0.2               # 80% train, 20% test
RANDOM_STATE = 42
# ----------------------------

classes = ["cats", "dogs"]
X = []
y = []

# 1. Load & preprocess images
for label, cls in enumerate(classes):
    folder = os.path.join(DATA_DIR, cls)
    for file in os.listdir(folder):
        img_path = os.path.join(folder, file)
        img = cv2.imread(img_path)

        if img is None:
            continue  # skip broken files

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)   # use grayscale
        X.append(img.flatten())                       # 64*64 -> 4096 features
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Total samples:", X.shape[0])

# 2. Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

# 3. Train SVM model
svm_model = SVC(kernel="rbf", gamma="scale")   # you can try 'linear' as well
svm_model.fit(X_train, y_train)

# 4. Evaluate
y_pred = svm_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=classes))

# 5. Predict on a single image
def predict_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    feat = img.flatten().reshape(1, -1)
    pred = svm_model.predict(feat)[0]
    print("Prediction:", classes[pred])

# Example:
# predict_image("dataset/cats/some_cat.jpg")
# predict_image("dataset/dogs/some_dog.jpg")
