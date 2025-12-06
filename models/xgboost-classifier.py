from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV, GridSearchCV
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, roc_curve, auc, RocCurveDisplay
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import pandas as pd
import matplotlib.pyplot as plt
import joblib


data = pd.read_csv("data/cybersecurity_intrusion_data.csv")
X = data.drop("attack_detected", axis=1)
y = data["attack_detected"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, shuffle=True, random_state=42)

param_grid = {
    "n_estimators": [100, 200, 400, 800],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "gamma": [0, 0.1, 0.3, 1],
    "min_child_weight": [1, 3, 5],
    "tree_method" : ['hist'], 
}

#search = RandomizedSearchCV(RandomForestClassifier(), param_grid, n_iter=10, n_jobs=-1, cv=3, random_state=42, scoring='f1')
search = GridSearchCV(XGBClassifier(), param_grid, n_jobs=-1, cv=5, scoring='f1')


numerical_cols = ['network_packet_size', 'login_attempts', 'session_duration', 'ip_reputation_score', 'failed_logins']
categorical_cols = ['protocol_type', 'encryption_used', 'browser_type', 'unusual_time_access']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(), categorical_cols)
    ])

model_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', search)])

model_pipeline.fit(X_train, y_train)

print(f"Best parameters: {model_pipeline.named_steps['model'].best_params_}")
#print(f"Best estimator: {model_pipeline.named_steps['model'].best_estimator_}")


final_model = model_pipeline.named_steps['model'].best_estimator_

final_model_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', final_model)
])

final_model_pipeline.fit(X_train, y_train)

y_pred = final_model_pipeline.predict(X_test)
y_pred_proba = final_model_pipeline.predict_proba(X_test)[:, 1]
print(confusion_matrix := confusion_matrix(y_test, y_pred, labels=final_model_pipeline.named_steps['model'].classes_))
display = ConfusionMatrixDisplay(confusion_matrix)
display.plot()
print()
report = classification_report(y_test, y_pred)
print(report)
plt.show()
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)
display = RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=roc_auc)
display.plot()
plt.show()

joblib.dump(final_model_pipeline, "saved-models/xgboost_model_pipeline.joblib")