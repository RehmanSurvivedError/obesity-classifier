# 🏋️ Obesity Classifier – Machine Learning Project

An end-to-end **Machine Learning–powered Obesity Classification system** built with Python. This project trains multiple ML models, saves preprocessing and model artifacts, and exposes predictions through a **FastAPI** web service.

---

## 📌 Project Overview

This project predicts **obesity categories** based on user health and lifestyle inputs. It follows a clean ML workflow:

1. Data preprocessing
2. Model training & evaluation
3. Model persistence (saved artifacts)
4. REST API for inference

---

## 📂 Project Structure

```
OBESITY_CLASSIFIER_ML/
│
├── artifacts/                  # Saved ML artifacts
│   ├── label_encoder.pkl
│   ├── model.pkl
│   ├── stacking_model.pkl
│   ├── preprocessor.pkl
│   └── model_info.txt
│
├── data/                       # Dataset (raw/processed)
│
├── src/                        # Core ML logic
│   ├── preprocess.py           # Data preprocessing logic
│   ├── train.py                # Model training pipeline
│   ├── predict.py              # Prediction helper
│   └── __pycache__/
│
├── app.py                      # FastAPI application
├── client.py                   # API client for testing
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignored files
└── README.md                   # Project documentation
```

---

## ⚙️ Tech Stack

* **Language:** Python 3.9+
* **ML:** scikit-learn
* **API:** FastAPI
* **Server:** Uvicorn
* **Serialization:** Pickle

---

## 🚀 Setup Instructions

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/<your-username>/Obesity_Classifier_ML.git
cd Obesity_Classifier_ML
```

---

### 2️⃣ Create Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

---

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🧠 Training the Model (Step-by-Step)

⚠️ **You must train the model before starting the API**

### Step 1: Train the Model

```bash
python src/train.py
```

✔ This will:

* Preprocess data
* Train ML models
* Save trained models & encoders inside `artifacts/`

---

## 🌐 Running the API Server

### Step 2: Start FastAPI Server

```bash
uvicorn app:app --reload
```

✔ Server will start at:

```
http://127.0.0.1:8000
```

---

## 📊 API Usage

### Swagger UI (Recommended)

Open your browser and go to:

```
http://127.0.0.1:8000/docs
```

You can test the prediction API interactively from there.

---

## 🧪 Testing with Client Script

You can also test predictions using:

```bash
python client.py
```

---

## 📦 Model Artifacts Explained

| File                 | Purpose                        |
| -------------------- | ------------------------------ |
| `model.pkl`          | Trained base ML model          |
| `stacking_model.pkl` | Ensemble stacking model        |
| `preprocessor.pkl`   | Feature preprocessing pipeline |
| `label_encoder.pkl`  | Output label encoding          |
| `model_info.txt`     | Training metadata              |

---


## 📌 Future Improvements

* Add model evaluation metrics endpoint
* Dockerize the application
* Deploy on cloud (Render / Railway)
* Add frontend UI

---

## 👤 Author

**Abdul Rehman**
Aspiring ML Engineer | Python Developer

---

## ⭐ Support

If you found this project helpful:

* ⭐ Star the repository
* 🍴 Fork it
* 🐛 Report issues

---