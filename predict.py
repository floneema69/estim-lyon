import pickle
from pathlib import Path

import numpy as np
import xgboost as xgb
from fastapi import FastAPI
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model.json"
DV_PATH = BASE_DIR / "model" / "dv.pkl"

model = xgb.Booster()
model.load_model(str(MODEL_PATH))

with DV_PATH.open("rb") as dv_file:
    dv = pickle.load(dv_file)

FEATURES = list(dv.get_feature_names_out())


class Appartement(BaseModel):
    code_commune: str
    surface_reelle_bati: float
    nombre_pieces_principales: int
    longitude: float
    latitude: float
    neuf: bool
    annee: int
    mois: int


def predict_price(appartement: Appartement) -> int:
    X = dv.transform([appartement.model_dump()])
    dmatrix = xgb.DMatrix(X, feature_names=FEATURES)
    prediction = model.predict(dmatrix)
    return round(float(np.expm1(prediction[0])))


app = FastAPI()


@app.get("/")
def read_root():
    return {"status": "ok"}


@app.post("/predict")
def predict(appartement: Appartement):
    return {"price": predict_price(appartement)}