import os
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import StackingClassifier

# Get the absolute path to the project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def train_models():
    # Use absolute path for data
    data_path = os.path.join(BASE_DIR, 'data', 'ObesityDataSet_raw_and_data_sinthetic.csv')
    print(f"Looking for data at: {data_path}")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found at {data_path}")

    df = pd.read_csv(data_path)

    # Preprocessing
    categorical_cols = ['Gender', 'family_history_with_overweight', 'FAVC', 'CAEC']
    for col in categorical_cols:
        df[col] = df[col].str.lower()

    # BMI
    df["BMI"] = df["Weight"] / (df["Height"] ** 2)

    # Age group
    def age_group(age):
        if age <= 30:
            return "young"
        elif age <= 45:
            return "adult"
        else:
            return "senior"

    df['AgeGroup'] = df['Age'].apply(age_group)

    # Data augmentation
    older = df[df['Age'] > 32]
    df = pd.concat([df, older.sample(n=150, replace=True)], ignore_index=True)

    # Features
    features = [
        'BMI', 'Gender', 'family_history_with_overweight',
        'FAVC', 'FCVC', 'NCP', 'CAEC', 'CH2O', 'FAF', 'TUE', 'AgeGroup'
    ]

    X = df[features]
    y = df['NObeyesdad']

    # Feature groups
    categorical_features = ['Gender', 'family_history_with_overweight', 'FAVC', 'CAEC', 'AgeGroup']
    numeric_features = ['BMI', 'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
            ('num', 'passthrough', numeric_features)
        ]
    )

    # Encode target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42
    )

    # ========== MODEL 1: ORIGINAL RANDOM FOREST ==========
    print("\n" + "=" * 50)
    print("Training Original Random Forest Model...")
    print("=" * 50)

    original_model = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42))
    ])

    original_model.fit(X_train, y_train)
    y_pred_original = original_model.predict(X_test)
    original_accuracy = accuracy_score(y_test, y_pred_original)

    print(f"Original Model Accuracy: {original_accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_original, target_names=le.classes_))

    # ========== MODEL 2: STACKING MODEL ==========
    print("\n" + "=" * 50)
    print("Training Stacking Ensemble Model...")
    print("=" * 50)

    # Transform data for stacking
    X_train_encoded = preprocessor.fit_transform(X_train)
    X_test_encoded = preprocessor.transform(X_test)

    # Base learners
    base_learners = [
        ('random_forest', RandomForestClassifier(n_estimators=200, random_state=42)),
        ('gradient_boost', GradientBoostingClassifier(n_estimators=100, random_state=42)),
        ('knn', KNeighborsClassifier(n_neighbors=5)),
        ('svm', SVC(kernel='rbf', probability=True, random_state=42))
    ]

    # Stacking model
    stacking_model = StackingClassifier(
        estimators=base_learners,
        final_estimator=LogisticRegression(max_iter=1000, random_state=42),
        cv=5,
        stack_method='predict_proba'
    )

    stacking_model.fit(X_train_encoded, y_train)
    y_pred_stacking = stacking_model.predict(X_test_encoded)
    stacking_accuracy = accuracy_score(y_test, y_pred_stacking)

    print(f"Stacking Model Accuracy: {stacking_accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_stacking, target_names=le.classes_))

    # ========== COMPARISON & SAVING ==========
    print("\n" + "=" * 50)
    print("PERFORMANCE COMPARISON")
    print("=" * 50)
    print(f"Original Model:  {original_accuracy:.4f}")
    print(f"Stacking Model:  {stacking_accuracy:.4f}")
    print(f"Improvement:     {(stacking_accuracy - original_accuracy) * 100:.2f}%")

    # Create artifacts directory with absolute path
    artifacts_dir = os.path.join(BASE_DIR, "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)

    # Always save original model
    joblib.dump(original_model, os.path.join(artifacts_dir, "model.pkl"))
    joblib.dump(preprocessor, os.path.join(artifacts_dir, "preprocessor.pkl"))
    joblib.dump(le, os.path.join(artifacts_dir, "label_encoder.pkl"))

    # Save stacking model if better
    best_model = original_model
    best_model_name = "original"

    if stacking_accuracy > original_accuracy:
        # Save stacking model with its components
        stacking_components = {
            'stacking_model': stacking_model,
            'preprocessor': preprocessor,
            'label_encoder': le
        }
        joblib.dump(stacking_components, os.path.join(artifacts_dir, "stacking_model.pkl"))
        best_model = stacking_model
        best_model_name = "stacking"
        print(f"\n✓ Stacking model saved (accuracy improved by {(stacking_accuracy - original_accuracy) * 100:.2f}%)")
    else:
        print(f"\n✓ Original model saved (stacking didn't improve accuracy)")

    # Save best model info
    info_path = os.path.join(artifacts_dir, "model_info.txt")
    with open(info_path, "w") as f:
        f.write(f"Best Model: {best_model_name}\n")
        f.write(f"Accuracy: {max(original_accuracy, stacking_accuracy):.4f}\n")
        f.write(f"Original Accuracy: {original_accuracy:.4f}\n")
        f.write(f"Stacking Accuracy: {stacking_accuracy:.4f}\n")

    print(f"\n✓ All models and artifacts saved to '{artifacts_dir}/' directory")
    print(f"✓ Best model: {best_model_name.upper()} with accuracy {max(original_accuracy, stacking_accuracy):.4f}")

    return original_model, stacking_model, le, preprocessor


if __name__ == "__main__":
    train_models()