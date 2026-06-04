# 🤟 AI-Based Sign Language Translator

This project is an AI-powered Sign Language Recognition System that detects hand gestures in real-time using webcam and converts them into text.

---

## 🚀 Features

- Real-time hand gesture detection
- 5 Sign Language classes:
  - Hello
  - Thank You
  - Yes
  - No
  - I Love You
- MediaPipe Hand Tracking
- Machine Learning Model (Random Forest)
- Live webcam prediction
- Easy-to-run Python project

---

## 🧠 Tech Stack

- Python 🐍
- OpenCV 👁
- MediaPipe ✋
- NumPy
- Scikit-learn 🤖
- Pickle

---

## 📂 Project Structure

AI_SignLanguage_Translator/
│
├── dataset/                 # Collected images
├── models/
│   ├── X.npy
│   ├── y.npy
│   └── sign_model.pkl
├── scripts/
│   ├── collect_data.py
│   ├── extract_landmarks.py
│   ├── train_model.py
│   └── realtime_predict.py
├── README.md

pip install opencv-python mediapipe numpy scikit-learn

python scripts/collect_data.py

python scripts/extract_landmarks.py

python scripts/train_model.py

python scripts/realtime_predict.py

press q to quit