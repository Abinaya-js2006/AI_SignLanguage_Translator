import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle
import os

# load dataset
X = np.load("models/X.npy")
y = np.load("models/y.npy")

# split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# model create
model = RandomForestClassifier()
model.fit(X_train, y_train)

# accuracy
acc = model.score(X_test, y_test)
print("Accuracy:", acc)

# save model
os.makedirs("models", exist_ok=True)

with open("models/sign_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model Saved Successfully")