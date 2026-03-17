"""
model.py — XGBoost "Good Day" Prediction Engine
==================================================
Handles the full ML lifecycle:
  1. Training on historical features + labels
  2. Persistence (save/load model as JSON)
  3. Live prediction with probability output
  4. Automated weekly retraining with new data
  5. Model metadata logging to DuckDB
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Tuple, Optional, Dict

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    precision_score,
    recall_score,
)

from config import (
    XGB_N_ESTIMATORS, XGB_MAX_DEPTH, XGB_LEARNING_RATE,
    GOOD_DAY_ATR_MULTIPLIER, GOOD_DAY_CLOSE_PERCENTILE,
    MODEL_PATH, PRIMARY_SYMBOL,
    logger,
)
from features import (
    build_historical_features,
    label_good_days,
    FEATURE_NAMES,
)
import database as db

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL WRAPPER
# ═══════════════════════════════════════════════════════════════════════════════

class GoodDayModel:
    """
    Wraps an XGBoost classifier for "Good Day" prediction.

    The model predicts P(good_day) from pre-market features.
    If P > 0.5, the bot trades; otherwise, it sits in cash.
    """

    def __init__(self):
        self.model: Optional[xgb.XGBClassifier] = None
        self.feature_names: list = FEATURE_NAMES
        self.version: int = 0
        self.metrics: Dict = {}
        self.feature_importances: Dict[str, float] = {}

    # ── Training ─────────────────────────────────────────────────────────────

    def train(
        self,
        historical_data: Dict[str, pd.DataFrame],
        macro_flags: Optional[pd.Series] = None,
    ) -> Dict:
        """
        Full training pipeline:
          1. Build feature matrix from historical data
          2. Generate "Good Day" labels
          3. Train XGBoost with time-series cross-validation
          4. Log metrics and save model

        Returns
        -------
        dict
            Training metrics (accuracy, f1, feature importances).
        """
        logger.info("=" * 60)
        logger.info("STARTING MODEL TRAINING")
        logger.info("=" * 60)

        # ── Step 1: Build features ───────────────────────────────────────────
        X = build_historical_features(historical_data, macro_flags)

        # ── Step 2: Generate target labels ───────────────────────────────────
        spy = historical_data[PRIMARY_SYMBOL]
        y_full = label_good_days(spy, GOOD_DAY_ATR_MULTIPLIER, GOOD_DAY_CLOSE_PERCENTILE)

        # Align X and y on their shared index
        shared_idx = X.index.intersection(y_full.index)
        X = X.loc[shared_idx]
        y = y_full.loc[shared_idx]

        # Ensure feature column ordering is consistent
        # Some features may be missing if data sources failed; fill with 0
        for col in self.feature_names:
            if col not in X.columns:
                X[col] = 0
        X = X[self.feature_names]

        logger.info(f"Training set: {len(X)} samples, {X.shape[1]} features")
        logger.info(f"Target distribution: {y.value_counts().to_dict()}")

        # ── Step 3: Time-series cross-validation ─────────────────────────────
        # We use TimeSeriesSplit to respect temporal ordering — never train on
        # future data to predict the past.
        tscv = TimeSeriesSplit(n_splits=5)
        cv_scores = {"accuracy": [], "f1": [], "precision": [], "recall": []}

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            # Handle class imbalance with scale_pos_weight
            n_neg = (y_train == 0).sum()
            n_pos = (y_train == 1).sum()
            scale_weight = n_neg / n_pos if n_pos > 0 else 1.0

            fold_model = xgb.XGBClassifier(
                n_estimators=XGB_N_ESTIMATORS,
                max_depth=XGB_MAX_DEPTH,
                learning_rate=XGB_LEARNING_RATE,
                scale_pos_weight=scale_weight,
                objective="binary:logistic",
                eval_metric="logloss",
                use_label_encoder=False,
                random_state=42,
                n_jobs=-1,
            )
            fold_model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            y_pred = fold_model.predict(X_val)
            cv_scores["accuracy"].append(accuracy_score(y_val, y_pred))
            cv_scores["f1"].append(f1_score(y_val, y_pred, zero_division=0))
            cv_scores["precision"].append(precision_score(y_val, y_pred, zero_division=0))
            cv_scores["recall"].append(recall_score(y_val, y_pred, zero_division=0))

        # Log CV results
        for metric, scores in cv_scores.items():
            mean_score = np.mean(scores)
            logger.info(f"  CV {metric}: {mean_score:.4f} (±{np.std(scores):.4f})")

        # ── Step 4: Train final model on ALL data ────────────────────────────
        n_neg = (y == 0).sum()
        n_pos = (y == 1).sum()
        scale_weight = n_neg / n_pos if n_pos > 0 else 1.0

        self.model = xgb.XGBClassifier(
            n_estimators=XGB_N_ESTIMATORS,
            max_depth=XGB_MAX_DEPTH,
            learning_rate=XGB_LEARNING_RATE,
            scale_pos_weight=scale_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1,
        )
        self.model.fit(X, y, verbose=False)

        # ── Step 5: Extract feature importances ──────────────────────────────
        importances = self.model.feature_importances_
        self.feature_importances = {
            name: float(imp) for name, imp in zip(self.feature_names, importances)
        }
        # Sort descending
        self.feature_importances = dict(
            sorted(self.feature_importances.items(), key=lambda x: x[1], reverse=True)
        )

        logger.info("Top 5 features:")
        for i, (feat, imp) in enumerate(self.feature_importances.items()):
            if i >= 5:
                break
            logger.info(f"  {i + 1}. {feat}: {imp:.4f}")

        # ── Step 6: Save & log ───────────────────────────────────────────────
        self.version += 1
        self.metrics = {
            "accuracy": float(np.mean(cv_scores["accuracy"])),
            "f1": float(np.mean(cv_scores["f1"])),
            "precision": float(np.mean(cv_scores["precision"])),
            "recall": float(np.mean(cv_scores["recall"])),
            "n_samples": len(X),
        }

        self.save()
        self._log_metadata()

        logger.info(f"Model v{self.version} trained and saved.")
        logger.info("=" * 60)

        return self.metrics

    # ── Prediction ───────────────────────────────────────────────────────────

    def predict(self, features: pd.DataFrame) -> Tuple[int, float]:
        """
        Predict whether today is a "Good Day".

        Parameters
        ----------
        features : pd.DataFrame
            Single-row feature vector (from build_live_features).

        Returns
        -------
        tuple
            (prediction: 0 or 1, probability: float 0-1)
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() or load() first.")

        # Ensure correct column ordering
        for col in self.feature_names:
            if col not in features.columns:
                features[col] = 0
        X = features[self.feature_names]

        # Replace any infinities or NaN with 0 (defensive)
        X = X.replace([np.inf, -np.inf], 0).fillna(0)

        proba = self.model.predict_proba(X)[0]
        # proba[1] = P(good_day=1)
        probability = float(proba[1])
        prediction = int(probability >= 0.5)

        logger.info(
            f"PREDICTION: {'GOOD DAY ✓' if prediction else 'SIT OUT ✗'} "
            f"(P={probability:.3f})"
        )
        return prediction, probability

    # ── Persistence ──────────────────────────────────────────────────────────

    def save(self, path: Optional[Path] = None) -> None:
        """Save model to JSON format (portable, versionable)."""
        if self.model is None:
            logger.warning("No model to save.")
            return
        save_path = path or MODEL_PATH
        self.model.save_model(str(save_path))
        logger.info(f"Model saved → {save_path}")

    def load(self, path: Optional[Path] = None) -> bool:
        """
        Load a previously saved model. Returns True if successful.
        """
        load_path = path or MODEL_PATH
        if not load_path.exists():
            logger.warning(f"No saved model found at {load_path}")
            return False

        self.model = xgb.XGBClassifier()
        self.model.load_model(str(load_path))

        # Recover feature importances from loaded model
        try:
            importances = self.model.feature_importances_
            self.feature_importances = {
                name: float(imp) for name, imp in zip(self.feature_names, importances)
            }
            self.feature_importances = dict(
                sorted(self.feature_importances.items(), key=lambda x: x[1], reverse=True)
            )
        except Exception:
            logger.warning("Could not extract feature importances from loaded model.")

        logger.info(f"Model loaded from {load_path}")
        return True

    # ── Metadata Logging ─────────────────────────────────────────────────────

    def _log_metadata(self) -> None:
        """Write model version and metrics to DuckDB."""
        try:
            conn = db.get_connection()
            conn.execute("""
                INSERT INTO model_metadata
                    (version, trained_at, n_samples, accuracy, f1_score,
                     feature_importances, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (version) DO UPDATE SET
                    trained_at = excluded.trained_at,
                    n_samples = excluded.n_samples,
                    accuracy = excluded.accuracy,
                    f1_score = excluded.f1_score,
                    feature_importances = excluded.feature_importances
            """, [
                self.version,
                datetime.now(),
                self.metrics.get("n_samples", 0),
                self.metrics.get("accuracy", 0),
                self.metrics.get("f1", 0),
                json.dumps(self.feature_importances),
                f"Auto-trained v{self.version}",
            ])
            conn.close()
        except Exception as e:
            logger.error(f"Failed to log model metadata: {e}")

    # ── Retraining (called weekly by scheduler) ──────────────────────────────

    def retrain(self, historical_data: Dict[str, pd.DataFrame]) -> Dict:
        """
        Weekly retraining entrypoint.
        Pulls fresh data, rebuilds features, and re-fits the model.
        The old model is overwritten with the new one.
        """
        logger.info("WEEKLY RETRAIN triggered.")
        return self.train(historical_data)


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE-LEVEL SINGLETON
# ═══════════════════════════════════════════════════════════════════════════════
# Import this in other modules for shared model state.
good_day_model = GoodDayModel()
