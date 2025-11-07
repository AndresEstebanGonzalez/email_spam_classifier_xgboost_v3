"""
Train an email spam classifier using TF-IDF features and an XGBoost model.

This script:
1. Loads and preprocesses a spam/ham email dataset.
2. Cleans email text by removing HTML tags and non-alphanumeric characters.
3. Builds a Scikit-learn Pipeline integrating:
   - a custom text cleaning transformer,
   - TF-IDF vectorization,
   - an XGBoost classifier.
4. Performs hyperparameter tuning using GridSearchCV and 5-fold cross-validation.
5. Selects the best-performing model based on accuracy.
6. Saves both:
   - A report summarizing performance and best parameters.
   - The trained model pipeline as a .joblib file.

Outputs:
- Report file: reports/email_spam_xgboost_v3.txt
- Trained model: models/email_classifier_xgboost.joblib

Usage:
Run this script directly to train and export a new spam classifier model.
"""

#standard libraries
import re
import os

#third party libraries
import pandas as pd
from joblib import dump
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier

#data paths
DATA_PATH = "data/spam_ham_dataset.csv"
REPORT_PATH = "reports/email_spam_xgboost_v3.txt"
PIPELINE_PATH = "models/email_classifier_xgboost.joblib"

#read data
email_df = pd.read_csv(DATA_PATH, encoding="latin-1")
email_df = email_df[["text", "label_num"]]

#email text cleaner
def email_text_cleaner(emails):
    """
    Clean raw email text by removing HTML tags and non-alphanumeric characters.
    """
    clean_emails = []
    for email in emails:
        email = email.strip()
        email = re.sub(r"<.*?>", repl="", string=email)
        email = re.sub(r"[^A-Za-z0-9'\s]", repl="", string=email)
        clean_emails.append(email)
    return clean_emails

#pipeline
email_pipeline = Pipeline([
    ("preprocessor", FunctionTransformer(
        email_text_cleaner,
        validate=False
    )),
    ("vectorizer", TfidfVectorizer(
        stop_words="english",
        ngram_range=(1,2),
        lowercase=True,
        max_features=10000
        )),
    ("XGBClassifier", XGBClassifier(
        random_state=0,
        verbosity=1
        ))
])

SCORING = ["accuracy", "precision", "recall", "f1"]

#search space
SEARCH_SPACE = {
    "XGBClassifier__n_estimators": [300, 500],
    "XGBClassifier__learning_rate": [0.1, 0.2, 0.3],
    "XGBClassifier__max_depth": [3, 6]
}
#grid search
GS = GridSearchCV(
    email_pipeline,
    param_grid=SEARCH_SPACE,
    n_jobs=-1,
    scoring=SCORING,
    refit="accuracy",
    cv=5,
    verbose=2
)

#fit GS
GS.fit(email_df["text"], email_df["label_num"])

#ensure both folders exist
os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)

#simple report text
report = (
    "=== Email Spam Classifier Report ===\n\n"
    f"Best Accuracy: {GS.best_score_:.4f}\n\n"
    "Best Parameters:\n"
)

for param, value in GS.best_params_.items():
    report += f"  {param}: {value}\n"

#write report
with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write(report)

#save model
dump(GS.best_estimator_, PIPELINE_PATH)

print("Done.")
print("Report saved to:", REPORT_PATH)
print("Model saved to:", PIPELINE_PATH)
