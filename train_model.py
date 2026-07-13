import warnings
warnings.filterwarnings("ignore")

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split

# ============================================================
# PROJECT TITLE
# ============================================================

print("=" * 70)
print("RESUME SCREENING AND CANDIDATE CATEGORISATION SYSTEM")
print("=" * 70)

# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv("dataset/train.csv")

print("\nDataset Loaded Successfully")
print("Dataset Shape :", df.shape)

print("\nColumns")
print(df.columns.tolist())

# ============================================================
# KEEP REQUIRED COLUMNS
# ============================================================

df = df[["Resume_str", "Category"]]

# ============================================================
# REMOVE MISSING VALUES
# ============================================================

df.dropna(inplace=True)

print("\nMissing Values")
print(df.isnull().sum())

# ============================================================
# REMOVE DUPLICATES
# ============================================================

df.drop_duplicates(inplace=True)

print("\nDataset Shape After Removing Duplicates :", df.shape)

# ============================================================
# ORIGINAL DISTRIBUTION
# ============================================================

print("\nOriginal Distribution")

print(df["Category"].value_counts())

# ============================================================
# BALANCE DATASET
# ============================================================

minimum_samples = df["Category"].value_counts().min()

df = (

    df.groupby("Category", group_keys=False)

      .apply(

          lambda x: x.sample(

              minimum_samples,

              random_state=42

          )

      )

      .reset_index(drop=True)

)

print("\nBalanced Distribution")

print(df["Category"].value_counts())

# ============================================================
# FEATURES & TARGET
# ============================================================

X = df["Resume_str"]

y = df["Category"]

# ============================================================
# SAVE DEFAULT VALUES
# ============================================================

default_values = {

    "resume_text": X.iloc[0]

}

joblib.dump(

    default_values,

    "models/default_values.pkl"

)

print("\nDefault Values Saved")

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("\nTraining Shape :", X_train.shape)

print("Testing Shape  :", X_test.shape)
# ============================================================
# IMPORTS
# ============================================================

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# TF-IDF VECTORIZER
# ============================================================

tfidf = TfidfVectorizer(

    stop_words="english",

    lowercase=True,

    max_features=5000

)

print("\nTF-IDF Vectorizer Created Successfully")

# ============================================================
# MODELS
# ============================================================

models = {

    "Logistic Regression": LogisticRegression(

        max_iter=1000,

        random_state=42

    ),

    "Multinomial Naive Bayes": MultinomialNB(),

    "Linear SVM": LinearSVC(

        random_state=42

    ),

    "Decision Tree": DecisionTreeClassifier(

        random_state=42

    ),

    "Random Forest": RandomForestClassifier(

        n_estimators=200,

        random_state=42

    )

}

print("\n")
print("=" * 70)
print("MODELS LOADED")
print("=" * 70)

for model_name in models.keys():

    print(f"✓ {model_name}")

results = []

best_pipeline = None

best_accuracy = 0

best_model_name = ""

best_predictions = None

print("\n")
print("=" * 70)
print("MODEL TRAINING")
print("=" * 70)
# ============================================================
# TRAIN ALL MODELS
# ============================================================

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline([

        ("tfidf", tfidf),

        ("classifier", model)

    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    results.append({

        "Model": model_name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1 Score": f1

    })

    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_pipeline = pipeline

        best_model_name = model_name

        best_predictions = y_pred

# ============================================================
# MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n")
print("=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

# ============================================================
# BEST MODEL
# ============================================================

print("\n")
print("=" * 70)
print("BEST MODEL")
print("=" * 70)

print("Model :", best_model_name)

print(f"Accuracy : {best_accuracy:.4f}")

print("\nClassification Report\n")

print(

    classification_report(

        y_test,

        best_predictions,

        zero_division=0

    )

)

print("\nConfusion Matrix\n")

print(

    confusion_matrix(

        y_test,

        best_predictions

    )

)
# ============================================================
# SAVE BEST MODEL
# ============================================================

joblib.dump(
    best_pipeline,
    "models/resume_pipeline.pkl"
)

print("\n")
print("=" * 70)
print("MODEL SAVED SUCCESSFULLY")
print("=" * 70)

print("Saved To : models/resume_pipeline.pkl")

# ============================================================
# SAVE CATEGORY LABELS
# ============================================================

categories = sorted(df["Category"].unique())

joblib.dump(
    categories,
    "models/categories.pkl"
)

print("\nCategory Labels Saved")

# ============================================================
# TEST PREDICTION
# ============================================================

sample_resume = X.iloc[0]

prediction = best_pipeline.predict([sample_resume])[0]

print("\n")
print("=" * 70)
print("SAMPLE PREDICTION")
print("=" * 70)

print("Predicted Category :", prediction)

# ============================================================
# TRAINING COMPLETED
# ============================================================

print("\n")
print("=" * 70)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 70)