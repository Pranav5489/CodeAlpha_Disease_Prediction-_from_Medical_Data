import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


disease_order = ["Heart Disease", "Diabetes", "Breast Cancer"]
dataset_files = [
    "heart.csv",
    "diabetes_prediction_dataset.csv",
    "BREAST_CANCER_DATA.csv"
]

models = {}
scalers = {}
features = {}

def load_dataset(file):
    df = pd.read_csv(file)
    df = df.loc[:, ~df.columns.isin(["id", "Unnamed: 32"])]
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    df = df.fillna(df.median(numeric_only=True))
    target_candidates = ["target", "outcome", "diagnosis", "diabetes", "output"]
    target = next((c for c in df.columns if c.lower() in target_candidates), df.columns[-1])
    return df, target

print("\n================ TRAINING MODELS ================\n")

for name, file in zip(disease_order, dataset_files):
    df, target = load_dataset(file)

    X = df.drop(columns=[target])
    y = df[target]

    features[name] = list(X.columns)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    scalers[name] = scaler

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    best_model = None
    best_acc = 0
    for algo in [RandomForestClassifier(), SVC(probability=True)]:
        algo.fit(X_train, y_train)
        acc = accuracy_score(y_test, algo.predict(X_test))
        if acc > best_acc:
            best_acc = acc
            best_model = algo

    models[name] = best_model
    print(f"{name} | Accuracy: {round(best_acc * 100, 2)}%")


def get_common_inputs():
    print("\nEnter Common Details:\n")
    
    age = float(input("Age: "))
    gender = input("Gender (Male/Female): ").strip().lower()
    gender = 1 if gender in ["male", "m"] else 0
    
    return age, gender

def get_disease_specific_inputs(disease, common_age, common_gender):
    vals = {}
    print(f"\nEnter extra details for {disease}:\n")

    for f in features[disease]:
        if f.lower() == "age":
            vals[f] = common_age
        elif f.lower() in ["sex", "gender"]:
            vals[f] = common_gender
        else:
            val = input(f"{f}: ")
            if val.lower() in ["yes", "y"]: val = 1
            if val.lower() in ["no", "n"]: val = 0
            vals[f] = float(val)
    
    return pd.DataFrame([vals])


print("\n============== MENU ==============\n")
print("1 Predict Single Disease")
print("2 Full Health Check")

choice = int(input("\nSelect Option: "))

common_age, common_gender = get_common_inputs()

if choice == 1:
    print("\nSelect Disease:")
    for i, d in enumerate(disease_order):
        print(f"{i + 1}. {d}")
    disease = disease_order[int(input("\nEnter choice: ")) - 1]

    user_df = get_disease_specific_inputs(disease, common_age, common_gender)
    result = models[disease].predict(scalers[disease].transform(user_df))[0]

    print(f"\n➡ RESULT: {disease}: {'POSITIVE ❌' if result == 1 else 'NEGATIVE ✔'}")

elif choice == 2:
    print("\n⭐ FULL MEDICAL HEALTH CHECK ⭐\n")
    results = {}

    for disease in disease_order:
        user_df = get_disease_specific_inputs(disease, common_age, common_gender)
        result = models[disease].predict(scalers[disease].transform(user_df))[0]
        results[disease] = result

    print("\n========== FINAL REPORT ==========")
    for d, r in results.items():
        print(f"{d}: {'POSITIVE ❌' if r == 1 else 'NEGATIVE ✔'}")

else:
    print("Invalid Option ❌")