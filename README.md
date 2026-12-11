# 🎙️ Emotion Recognition from Speech (CodeAlpha Internship - Task 2)

## 📋 Task Overview
This project was built as **Task 2** for the **CodeAlpha Machine Learning Internship**[cite: 34].

- **Objective:** Recognize human emotions (e.g., happy, angry, sad, neutral, calm, fearful, disgust, surprised) from speech audio[cite: 34].
- **Approach:** Apply speech signal processing and deep learning techniques to classify emotional tone from vocal features[cite: 34].
- **Key Features Implemented:**
  - Extracted **MFCCs (Mel-Frequency Cepstral Coefficients)** acoustic features[cite: 34].
  - Built and trained a **1D Convolutional Neural Network (1D CNN)** deep learning model[cite: 34].
  - Trained and evaluated on the **RAVDESS** (Ryerson Audio-Visual Database of Emotional Speech and Song) dataset across 24 actors (1,440 samples)[cite: 34].

---

## 🛠️ Tech Stack
- **Language:** Python
- **Deep Learning:** TensorFlow / Keras
- **Data & Signal Processing:** NumPy, Pandas, Scikit-Learn, Joblib
- **Visualization:** Matplotlib, Seaborn

---

## 📂 Repository Structure
```text
CodeAlpha_Emotion-Recognition-from-Speech/
├── ERS.ipynb                     # Complete Jupyter Notebook (data loading, training, evaluation)
├── ravdess_features.csv          # Extracted MFCC feature dataset (1,440 rows)
├── speech_emotion_model.keras    # Saved trained 1D CNN model
├── scaler.pkl                    # Fitted StandardScaler for feature normalization
├── label_encoder.pkl             # Fitted LabelEncoder for emotion classes
├── training_curves.png           # Training vs. Validation Accuracy & Loss plot
└── README.md                     # Project documentation
