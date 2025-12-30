# 🧠 Disease Prediction System using Machine Learning

A Machine Learning-based CLI system that predicts the likelihood of **Heart Disease**, **Diabetes**, and **Breast Cancer** using patient medical inputs.

Users can check:
✔ Single Disease Prediction  
✔ Full Medical Health Check (All 3 diseases together)  

This project helps provide early risk assessment based on medical parameters.

---

## ✨ Features

- Predicts **3 major diseases** with high accuracy  
- User-friendly command-line input  
- Automatic best-model selection for each disease  
- StandardScaler for data normalization  
- POSITIVE ❌ / NEGATIVE ✔ output style  

---

## 🛠 Technologies Used

| Area | Technology |
|------|------------|
| Language | Python |
| ML Libraries | Pandas, NumPy, Scikit-learn |
| Algorithms | RandomForestClassifier, SVC |
| Environment | Virtual Environment (.venv) |

---

## 📂 Project Structure

Disease-Prediction-System
│── DiseasePrediction.py
│── heart.csv
│── diabetes_prediction_dataset.csv
│── BREAST_CANCER_DATA.csv
│── requirements.txt
│── README.md

---

## 🔍 Machine Learning Workflow

1️⃣ Data Cleaning and Preprocessing  
2️⃣ Label Encoding for Categorical Values  
3️⃣ Missing Value Handling  
4️⃣ Feature Scaling using StandardScaler  
5️⃣ Train-Test Split  
6️⃣ Train ML Models (RF + SVM)  
7️⃣ Highest Accuracy Model Selection  
8️⃣ Live User Prediction  

---

## 🎯 Model Accuracies

| Disease | Best Model | Accuracy |
|--------|------------|----------|
| Heart Disease | SVM / RandomForest | ~98.5% |
| Diabetes | SVM / RandomForest | ~97.0% |
| Breast Cancer | SVM / RandomForest | ~97.3% |

---

## ▶ How to Run

### 1️⃣ Create and Activate Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate

2️⃣ Install Required Packages

pip install -r requirements.txt

3️⃣ Run the Program

python DiseasePrediction.py

🧪 Sample Input & Output

🩺 Single Disease Prediction

🫀 Heart Disease Example

Input

Select Option: 1
Enter Common Details:
Age: 55
Gender: Male

Select Disease:
1. Heart Disease

Enter extra details for Heart Disease...

Output

➡ RESULT: Heart Disease: POSITIVE ❌

🩸 Diabetes Example
Input

Select Option: 1
Enter Common Details:
Age: 40
Gender: Female

Select Disease:
2. Diabetes

Enter extra details for Diabetes...

Output

➡ RESULT: Diabetes: NEGATIVE ✔

⭐ Full Health Check Example

Output

========== FINAL REPORT ==========
Heart Disease: NEGATIVE ✔
Diabetes: NEGATIVE ✔
Breast Cancer: POSITIVE ❌