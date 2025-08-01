
# 💓 Heart Disease Prediction App

An intelligent machine learning web app that predicts the likelihood of heart disease based on patient health indicators.

---

## 📌 Features

- Predicts **heart disease presence** from 13 medical input fields
- Uses a **Random Forest Classifier** (tuned via GridSearchCV)
- **Responsive UI** built with **Streamlit**
- Includes **model & scaler saving** using `joblib`
- Styled with custom **CSS** for better UX

---

## 🧠 ML Workflow

1. **Data Source**: UCI Heart Disease Dataset
2. **Preprocessing**: Scaling with `StandardScaler`
3. **Model**: Tuned Random Forest
4. **Evaluation**: Accuracy, Precision, Recall, F1 Score
5. **Deployment**: Streamlit Web App

---

## 📂 Folder Structure

```
├── app.py                 # Streamlit app
├── rf_model.pkl           # Trained ML model
├── scaler.pkl             # Fitted StandardScaler
├── requirements.txt       # Python dependencies
└── README.md              # Project overview
```

---

## ⚙️ Requirements

```
streamlit
scikit-learn
numpy
pandas
joblib
```

Install with:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run Locally

```bash
streamlit run app.py
```

---

## 📜 Disclaimer

This project is built **for educational purposes only**. It is **not a diagnostic tool** and should **not be used as medical advice**.
