# CodeAlpha_Emotion-Recognition-from-Speech

# Emotion Recognition from Speech (CodeAlpha Task 2)

A deep learning model that recognizes human emotions from speech audio features using a **1D Convolutional Neural Network (1D CNN)** trained on the **RAVDESS** dataset.

## Emotions Classified
- Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised

## Tech Stack
- **Language:** Python
- **Libraries:** TensorFlow / Keras, NumPy, Pandas, Scikit-Learn, Matplotlib, Seaborn

## Workflow
1. **Feature Loading:** Parsed pre-extracted acoustic features (`.npy` arrays) across 24 actors (1,440 samples) and exported them to `ravdess_features.csv`.
2. **Preprocessing:** Encoded labels with `LabelEncoder` and normalized features with `StandardScaler`.
3. **Model Architecture:** Built a 1D CNN with `Conv1D`, `BatchNormalization`, `MaxPooling1D`, and `Dropout` layers using `EarlyStopping`.
4. **Evaluation:** Evaluated using accuracy, classification report (precision, recall, F1-score), and a confusion matrix.

## Saved Artifacts
- `ERS.ipynb` — Complete training and evaluation notebook
- `speech_emotion_model.keras` — Trained 1D CNN model
- `scaler.pkl` & `label_encoder.pkl` — Fitted preprocessing objects