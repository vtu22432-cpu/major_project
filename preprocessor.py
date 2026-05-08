"""
ThyroAI - Preprocessing Pipeline
Handles feature engineering, imputation, and scaling for inference.
"""

import os
import pickle
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any

logger = logging.getLogger("ThyroAI.preprocessor")

# ─── Feature Schema ───────────────────────────────────────────────────────────
NUMERIC_FEATURES = ["age", "TSH", "T3", "TT4", "T4U", "FTI", "TBG"]

BOOL_FEATURES = [
    "on_thyroxine", "query_on_thyroxine", "on_antithyroid_meds", "sick",
    "pregnant", "thyroid_surgery", "I131_treatment", "query_hypothyroid",
    "query_hyperthyroid", "lithium", "goitre", "tumor", "hypopituitary", "psych",
    "TSH_measured", "T3_measured", "TT4_measured", "T4U_measured",
    "FTI_measured", "TBG_measured",
]

CATEGORICAL_FEATURES = ["sex", "referral_source"]

# Medians for imputation fallback (from UCI dataset statistics)
DEFAULT_MEDIANS = {
    "age": 38.0,
    "TSH": 1.3,
    "T3": 1.7,
    "TT4": 107.0,
    "T4U": 0.99,
    "FTI": 110.0,
    "TBG": 32.0,
}

SEX_MAP = {"F": 0, "M": 1, "f": 0, "m": 1}
REFERRAL_MAP = {
    "SVHC": 0, "other": 1, "SVI": 2, "STMW": 3,
    "SVHD": 4, "": 1, "nan": 1,
}


class Preprocessor:
    """
    Preprocesses patient input for model inference.
    Loads sklearn pipeline artifacts if available; otherwise uses rule-based fallback.
    """

    def __init__(self, artifacts_dir: str = "saved_models"):
        self.artifacts_dir = artifacts_dir
        self.scaler = None
        self.imputer = None
        self._load_artifacts()

    def _load_artifacts(self):
        """Attempt to load scaler/imputer from disk."""
        scaler_path = os.path.join(self.artifacts_dir, "scaler.pkl")
        imputer_path = os.path.join(self.artifacts_dir, "imputer.pkl")

        if os.path.exists(scaler_path):
            try:
                with open(scaler_path, "rb") as f:
                    self.scaler = pickle.load(f)
                logger.info("[PREPROC] Scaler loaded.")
            except Exception as e:
                logger.warning(f"[PREPROC] Could not load scaler: {e}")

        if os.path.exists(imputer_path):
            try:
                with open(imputer_path, "rb") as f:
                    self.imputer = pickle.load(f)
                logger.info("[PREPROC] Imputer loaded.")
            except Exception as e:
                logger.warning(f"[PREPROC] Could not load imputer: {e}")

    def _impute_numeric(self, row: Dict) -> Dict:
        """Fill missing numeric values with medians."""
        for feat in NUMERIC_FEATURES:
            val = row.get(feat)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                row[feat] = DEFAULT_MEDIANS.get(feat, 0.0)
            else:
                try:
                    row[feat] = float(val)
                except (ValueError, TypeError):
                    row[feat] = DEFAULT_MEDIANS.get(feat, 0.0)
        return row

    def _encode_bool(self, row: Dict) -> Dict:
        """Convert boolean features to 0/1."""
        for feat in BOOL_FEATURES:
            val = row.get(feat)
            if val is None:
                row[feat] = 0
            elif isinstance(val, bool):
                row[feat] = int(val)
            elif isinstance(val, (int, float)):
                row[feat] = int(bool(val))
            elif isinstance(val, str):
                row[feat] = 1 if val.lower() in ("true", "t", "1", "yes") else 0
            else:
                row[feat] = 0
        return row

    def _encode_categorical(self, row: Dict) -> Dict:
        """Encode sex and referral_source."""
        sex = str(row.get("sex", "F") or "F")
        row["sex_encoded"] = SEX_MAP.get(sex, 0)

        ref = str(row.get("referral_source", "other") or "other")
        row["referral_source_encoded"] = REFERRAL_MAP.get(ref, 1)
        return row

    def _feature_engineering(self, row: Dict) -> Dict:
        """Add engineered features."""
        tsh = row.get("TSH", DEFAULT_MEDIANS["TSH"]) or DEFAULT_MEDIANS["TSH"]
        t3 = row.get("T3", DEFAULT_MEDIANS["T3"]) or DEFAULT_MEDIANS["T3"]
        tt4 = row.get("TT4", DEFAULT_MEDIANS["TT4"]) or DEFAULT_MEDIANS["TT4"]
        fti = row.get("FTI", DEFAULT_MEDIANS["FTI"]) or DEFAULT_MEDIANS["FTI"]
        age = row.get("age", DEFAULT_MEDIANS["age"]) or DEFAULT_MEDIANS["age"]

        row["TSH_T3_ratio"] = tsh / t3 if t3 != 0 else 0.0
        row["TT4_T3_ratio"] = tt4 / t3 if t3 != 0 else 0.0
        row["FTI_TSH_product"] = fti * tsh
        row["age_squared"] = float(age) ** 2
        row["age_group"] = min(int(float(age) // 10), 9)
        return row

    def _build_feature_vector(self, row: Dict) -> np.ndarray:
        """Assemble final feature vector in consistent order."""
        ordered_features = (
            NUMERIC_FEATURES
            + BOOL_FEATURES
            + ["sex_encoded", "referral_source_encoded"]
            + ["TSH_T3_ratio", "TT4_T3_ratio", "FTI_TSH_product", "age_squared", "age_group"]
        )
        vector = []
        for feat in ordered_features:
            val = row.get(feat, 0.0)
            try:
                vector.append(float(val) if val is not None else 0.0)
            except (ValueError, TypeError):
                vector.append(0.0)

        return np.array(vector, dtype=np.float32).reshape(1, -1)

    def preprocess_single(self, data: Dict[str, Any]) -> np.ndarray:
        """
        Full pipeline: impute → encode → engineer → scale → return array.
        """
        row = dict(data)
        row = self._impute_numeric(row)
        row = self._encode_bool(row)
        row = self._encode_categorical(row)
        row = self._feature_engineering(row)
        X = self._build_feature_vector(row)

        # Scale if scaler is available
        if self.scaler is not None:
            try:
                X = self.scaler.transform(X)
            except Exception as e:
                logger.warning(f"[PREPROC] Scaling failed: {e} — using raw features")

        return X
