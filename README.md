Email Spam Classifier

Spam vs ham classifier using TF-IDF features and an XGBoost model.
Includes text cleaning, pipeline training, GridSearchCV tuning, and export of the best model.

Run Training

python email_spam_classifier_xgboost_v3.py

Output
	•	models/email_classifier_xgboost.joblib — trained model pipeline
	•	reports/email_spam_xgboost_v3.txt — best accuracy + chosen hyperparameters

Predict Example

from joblib import load
model = load("models/email_classifier_xgboost.joblib")
model.predict(["Win a free iPhone now!"])  # → 1 = spam, 0 = ham
