import os
import joblib
import mlflow
import mlflow.sklearn

# Configuration de MLflow (base de données du TP2)
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# 1. Charger le modèle champion depuis le Model Registry
model = mlflow.sklearn.load_model("models:/churn-model@champion")

# 2. Créer le dossier model s'il n'existe pas
os.makedirs("model", exist_ok=True)

# 3. Exporter le modèle dans un fichier Joblib
joblib.dump(model, "model/churn_model.joblib")

print("Champion exporté dans model/churn_model.joblib")