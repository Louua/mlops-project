import mlflow
import mlflow.sklearn
import pandas as pd

# Configuration de MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# 1. Charger le modèle champion via son alias
model = mlflow.sklearn.load_model("models:/churn-model@champion")

print("Variables attendues :", list(model.feature_names_in_))

# 2. Créer un nouveau client
client = pd.DataFrame([{
    "age": 35,
    "salaire": 2500,
    "abonnement": 1,
    "anciennete": 1,
    "consommation": 10
}])

# Réorganiser les colonnes selon l'ordre attendu par le modèle
client = client[list(model.feature_names_in_)]

# 3. Effectuer la prédiction
prediction = model.predict(client)[0]

# 4. Afficher le résultat
print("Le client va-t-il partir ? ->", "OUI" if prediction == 1 else "NON")