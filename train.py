from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import root_mean_squared_error
import xgboost as xgb
import pickle

df = pd.read_csv("data/dvf_lyon.csv", low_memory=False, dtype={"code_commune": str})
colonnes = [
    "id_mutation",
    "date_mutation",
    "nature_mutation",
    "valeur_fonciere",
    "code_commune",
    "surface_reelle_bati",
    "nombre_pieces_principales",
    "longitude",
    "latitude",
]

df = df[colonnes]
strings = list(df.select_dtypes(exclude="number").columns)
for col in strings:
    df[col] = df[col].str.lower().str.replace(" ", "_")
df = df[
    df["nature_mutation"].isin(["vente", "vente_en_l'état_futur_d'achèvement"])
].copy()
df["neuf"] = df["nature_mutation"].apply(
    lambda x: 1 if x == "vente_en_l'état_futur_d'achèvement" else 0
)
df = df.drop(columns=["nature_mutation"])

nb_lignes = df["id_mutation"].value_counts()
df = df[df["id_mutation"].isin(nb_lignes[nb_lignes == 1].index)].copy()
df = df.drop(columns=["id_mutation"])

df = df.dropna(
    subset=[
        "valeur_fonciere",
        "surface_reelle_bati",
        "nombre_pieces_principales",
        "longitude",
        "latitude",
    ]
)
df["date_mutation"] = pd.to_datetime(df["date_mutation"])
df["annee"] = df["date_mutation"].dt.year
df["mois"] = df["date_mutation"].dt.month
df = df.drop(columns=["date_mutation"])
df["prix_m2"] = df["valeur_fonciere"] / df["surface_reelle_bati"]
borne_basse = df["prix_m2"].quantile(0.01)
borne_haute = df["prix_m2"].quantile(0.99)
df = df[(df["prix_m2"] >= borne_basse) & (df["prix_m2"] <= borne_haute)]

df = df[
    (df["surface_reelle_bati"] >= 9)
    & (df["nombre_pieces_principales"] < 9)
    & (df["nombre_pieces_principales"] > 0)
]
print(df.shape)

df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=1)

df_full_train = df_full_train.reset_index(drop=True)
df_test = df_test.reset_index(drop=True)

y_full_train = np.log1p(df_full_train.valeur_fonciere.values)
y_test = np.log1p(df_test.valeur_fonciere.values)

del df_full_train["valeur_fonciere"]
del df_full_train["prix_m2"]
del df_test["valeur_fonciere"]
del df_test["prix_m2"]



dv_full = DictVectorizer()
X_full_train = dv_full.fit_transform(df_full_train.to_dict(orient="records"))
X_test = dv_full.transform(df_test.to_dict(orient="records"))

features_full = list(dv_full.get_feature_names_out())
dtrain_full = xgb.DMatrix(X_full_train, label=y_full_train, feature_names=features_full)
dtest = xgb.DMatrix(X_test, label=y_test, feature_names=features_full)
best_eta = 0.3
best_max_depth = 6
best_min_child_weight = 20
xgb_params = {
    "eta": best_eta,
    "max_depth": best_max_depth,
    "min_child_weight": best_min_child_weight,
    "objective": "reg:squarederror",
    "nthread": 8,
    "seed": 1,
    "verbosity": 0,
}
model = xgb.train(xgb_params, dtrain_full, num_boost_round=500)

y_pred_test = model.predict(dtest)
rmse_test = root_mean_squared_error(y_test, y_pred_test)
print(f"RMSE test : {rmse_test:.4f}, Exp(RMSE) : {np.exp(rmse_test):.3f}")

dossier = Path("model")
dossier.mkdir(parents=True, exist_ok=True)
model.save_model("model/model.json")
with open("model/dv.pkl", "wb") as f:
    pickle.dump(dv_full, f)
print("Modèle et DictVectorizer sauvegardés dans le dossier 'model'.")

