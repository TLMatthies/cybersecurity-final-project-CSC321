import joblib
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

random_forest_pipeline = joblib.load('saved-models/rf_model_pipeline.joblib')
model = random_forest_pipeline.named_steps['model']
feature_names = random_forest_pipeline.named_steps['preprocessor'].get_feature_names_out()
feature_importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
print(feature_importances)