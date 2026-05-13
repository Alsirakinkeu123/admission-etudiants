from fastapi import FastAPI
from pydantic import BaseModel

import pandas as pd
import joblib


model = joblib.load("model.pkl")

app = FastAPI(
    title="API Prédiction Admission",
    description="API de prédiction d'admission étudiant",
    version="1.0"
)


class StudentData(BaseModel):

    HeuresEtude: float
    NoteTest: float
    Absences: int
    Participation: int
    MoyenneSemestre: float


@app.get("/")
def home():

    return {
        "message": "API Admission Étudiant fonctionne "
    }


@app.post("/predict")
def predict(data: StudentData):

    input_data = pd.DataFrame([{
        "HeuresEtude": data.HeuresEtude,
        "NoteTest": data.NoteTest,
        "Absences": data.Absences,
        "Participation": data.Participation,
        "MoyenneSemestre": data.MoyenneSemestre
    }])

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    result = "Admis" if prediction == 1 else "Refusé"

    return {
        "prediction": result,
        "probabilite_admission": round(probability * 100, 2)
    }