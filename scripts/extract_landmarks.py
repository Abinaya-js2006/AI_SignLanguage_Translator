import cv2
import mediapipe as mp
import os
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True)

DATASET_PATH = "dataset"

X = []
y = []

labels = ["Hello", "ThankYou", "Yes", "No", "ILoveYou"]

for label_index, label in enumerate(labels):

    folder = os.path.join(DATASET_PATH, label)

    for img_name in os.listdir(folder):

        img_path = os.path.join(folder, img_name)

        img = cv2.imread(img_path)

        if img is None:
            continue

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        result = hands.process(rgb)

        if result.multi_hand_landmarks:

            landmarks = []

            for lm in result.multi_hand_landmarks[0].landmark:
                landmarks.append(lm.x)
                landmarks.append(lm.y)

            X.append(landmarks)
            y.append(label_index)

X = np.array(X)
y = np.array(y)

os.makedirs("models", exist_ok=True)

np.save("models/X.npy", X)
np.save("models/y.npy", y)

print("Landmarks Saved Successfully")
print("X Shape:", X.shape)
print("y Shape:", y.shape)
