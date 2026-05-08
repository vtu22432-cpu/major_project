"""
ThyroAI - FastAPI Backend
Main application routes and API endpoints
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, List
import pandas as pd
import io
import json
import logging

from models import ModelManager
from preprocessor import Preprocessor

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ThyroAI")

# ─── App Setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ThyroAI",
    description="Thyroid Disease Classification System — 27 classes, 10 models",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Global Instances ─────────────────────────────────────────────────────────
model_manager = ModelManager()
preprocessor = Preprocessor()

# ─── Schemas ──────────────────────────────────────────────────────────────────
class PatientInput(BaseModel):
    age: Optional[float] = Field(None, description="Patient age")
    sex: Optional[str] = Field(None, description="M or F")
    on_thyroxine: Optional[bool] = Field(None)
    query_on_thyroxine: Optional[bool] = Field(None)
    on_antithyroid_meds: Optional[bool] = Field(None)
    sick: Optional[bool] = Field(None)
    pregnant: Optional[bool] = Field(None)
    thyroid_surgery: Optional[bool] = Field(None)
    I131_treatment: Optional[bool] = Field(None)
    query_hypothyroid: Optional[bool] = Field(None)
    query_hyperthyroid: Optional[bool] = Field(None)
    lithium: Optional[bool] = Field(None)
    goitre: Optional[bool] = Field(None)
    tumor: Optional[bool] = Field(None)
    hypopituitary: Optional[bool] = Field(None)
    psych: Optional[bool] = Field(None)
    TSH_measured: Optional[bool] = Field(None)
    TSH: Optional[float] = Field(None, description="TSH level")
    T3_measured: Optional[bool] = Field(None)
    T3: Optional[float] = Field(None)
    TT4_measured: Optional[bool] = Field(None)
    TT4: Optional[float] = Field(None)
    T4U_measured: Optional[bool] = Field(None)
    T4U: Optional[float] = Field(None)
    FTI_measured: Optional[bool] = Field(None)
    FTI: Optional[float] = Field(None)
    TBG_measured: Optional[bool] = Field(None)
    TBG: Optional[float] = Field(None)
    referral_source: Optional[str] = Field(None)
    model_name: Optional[str] = Field("Gradient Boosting", description="Model to use")

class ContactMessage(BaseModel):
    name: str
    email: str
    message: str

# ─── Risk & Recommendation Logic ──────────────────────────────────────────────
RISK_MAP = {
    "-": ("Low", "No thyroid disorder detected. Routine annual checkup recommended."),
    "A": ("High", "Hyperthyroid detected. Consult an endocrinologist immediately."),
    "AK": ("High", "Hyperthyroid with concurrent condition. Urgent specialist referral needed."),
    "B": ("Medium", "T3 toxic condition. Medication review and endocrinology consult advised."),
    "C": ("Medium", "Toxic goitre suspected. Imaging and specialist review recommended."),
    "C|I": ("Medium", "Toxic goitre / multinodular. Endocrinology evaluation needed."),
    "D": ("Medium", "Secondary toxic condition. Further hormonal workup advised."),
    "D|R": ("Medium", "Replacement therapy needed. Endocrinologist follow-up."),
    "E": ("High", "Primary hypothyroid. Begin levothyroxine therapy consultation."),
    "F": ("High", "Compensated hypothyroid. Close monitoring and specialist care."),
    "FK": ("High", "Hypothyroid with concurrent issue. Immediate endocrinology referral."),
    "G": ("Medium", "Secondary hypothyroid. Pituitary evaluation recommended."),
    "GI": ("Medium", "Secondary hypothyroid with iodine issue. Dietary and hormonal review."),
    "GK": ("Medium", "Secondary hypothyroid variant. Specialist consultation advised."),
    "GKJ": ("High", "Complex hypothyroid presentation. Comprehensive workup needed."),
    "H": ("Medium", "Decreased binding proteins. Monitor TSH and FTI levels."),
    "H|K": ("Medium", "Binding protein deficiency. Repeat labs in 4–6 weeks."),
    "I": ("Low", "Concurrent non-thyroid illness. Treat primary condition first."),
    "J": ("Low", "Concurrent illness suspected. Repeat thyroid panel after recovery."),
    "K": ("Low", "Increased binding proteins. Usually benign — monitor annually."),
    "KJ": ("Low", "Increased TBG variant. No immediate treatment required."),
    "L": ("Medium", "Generalized thyroid hormone resistance. Genetic counselling advised."),
    "LJ": ("Medium", "Resistance variant. Specialist guidance needed."),
    "M": ("Low", "Replacement therapy — adequately replaced. Continue current dose."),
    "MI": ("Medium", "Replacement with illness. Adjust dose after recovery."),
    "MK": ("Low", "Over-replaced on thyroxine. Reduce dose — consult physician."),
    "N": ("Low", "Antithyroid therapy — adequately treated. Routine monitoring."),
    "O": ("Low", "Antithyroid therapy ongoing. Monitor TSH/FTI quarterly."),
    "OI": ("Medium", "Antithyroid with illness. Adjust therapy — consult endocrinologist."),
    "P": ("Medium", "Pituitary hypothyroid. MRI pituitary evaluation recommended."),
    "Q": ("Medium", "Discordant assay. Repeat labs with different assay method."),
    "R": ("High", "Elevated TBG. Investigate hepatic or hormonal cause."),
    "S": ("Medium", "Empty sella / pituitary abnormality. MRI and endocrinology referral."),
}

def get_risk_info(label: str):
    return RISK_MAP.get(label, ("Medium", "Thyroid abnormality detected. Please consult an endocrinologist."))

# ─── Routes ───────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "service": "ThyroAI", "version": "1.0.0"}

@app.get("/models", tags=["Info"])
def list_models():
    """Return available models and their status."""
    return {
        "models": model_manager.get_model_status(),
        "default": "Gradient Boosting"
    }

@app.get("/model-results", tags=["Info"])
def get_model_results():
    """Return pre-computed model performance metrics."""
    try:
        with open("model_results.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return model_manager.get_dummy_results()

@app.post("/predict", tags=["Prediction"])
def predict_single(patient: PatientInput):
    """
    Predict thyroid condition for a single patient.
    Returns: predicted class, risk level, clinical recommendation.
    """
    try:
        data = patient.dict(exclude={"model_name"})
        model_name = patient.model_name or "Gradient Boosting"

        processed = preprocessor.preprocess_single(data)
        result = model_manager.predict(processed, model_name)

        label = result["label"]
        risk, recommendation = get_risk_info(label)

        return {
            "success": True,
            "prediction": label,
            "risk_level": risk,
            "recommendation": recommendation,
            "model_used": model_name,
            "confidence": result.get("confidence", None),
            "all_model_predictions": result.get("all_predictions", {}),
        }
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch-predict", tags=["Prediction"])
async def batch_predict(file: UploadFile = File(...), model_name: str = "Gradient Boosting"):
    """
    Predict thyroid conditions for a batch of patients via CSV upload.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted.")
    try:
        content = await file.read()
        df = pd.read_csv(io.StringIO(content.decode("utf-8")))

        if df.empty:
            raise HTTPException(status_code=400, detail="Uploaded CSV is empty.")

        results = []
        for idx, row in df.iterrows():
            try:
                data = row.to_dict()
                processed = preprocessor.preprocess_single(data)
                pred = model_manager.predict(processed, model_name)
                label = pred["label"]
                risk, recommendation = get_risk_info(label)
                results.append({
                    "row": int(idx) + 1,
                    "prediction": label,
                    "risk_level": risk,
                    "recommendation": recommendation,
                })
            except Exception as row_err:
                results.append({
                    "row": int(idx) + 1,
                    "prediction": "Error",
                    "risk_level": "Unknown",
                    "recommendation": f"Could not process row: {row_err}",
                })

        return {"success": True, "total_rows": len(df), "results": results}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch predict error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/contact", tags=["Contact"])
def contact(msg: ContactMessage):
    """Receive contact form submissions."""
    logger.info(f"[CONTACT] From: {msg.name} <{msg.email}> — {msg.message}")
    return {
        "success": True,
        "message": "Your message has been received. We'll get back to you shortly.",
    }
