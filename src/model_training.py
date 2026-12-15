"""
model_training.py
=================
Trains all three ML models for the Travel ML Project:
  A. Regression   — Flight Price Prediction (Linear Regression, Random Forest, XGBoost)
  B. Classification — Gender Prediction     (Logistic Regression, Random Forest)
  C. Recommendation — Hotel Recommendation  (Content-Based Filtering + Collaborative Filtering)

All experiments are logged with MLflow.
Best models are persisted to the /models directory.

Usage
-----
    python src/model_training.py
"""

import os
import sys
import warnings
import logging
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import joblib

from sklearn.linear_model   import LinearRegression, LogisticRegression
from sklearn.ensemble        import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from xgboost                 import XGBRegressor

warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.recommender import HotelRecommender
from src.data_processing import (
    load_datasets,
    prepare_flight_regression_data,
    prepare_classification_data,
    prepare_recommendation_data,
)
from src.utils import (
    regression_metrics,
    classification_metrics,
    save_model,
    save_artifact,
    print_section,
    feature_importance_df,
)

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── MLflow setup ───────────────────────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MLFLOW_URI = f"file://{os.path.join(ROOT_DIR, 'mlruns')}"
mlflow.set_tracking_uri(MLFLOW_URI)


# ==============================================================================
# A. REGRESSION — Flight Price Prediction
# ==============================================================================

def train_regression_models(flights: pd.DataFrame) -> dict:
    """
    Train Linear Regression, Random Forest Regressor, and XGBoost Regressor.
    Perform hyperparameter tuning for RF and XGB using GridSearchCV.
    Log all runs to MLflow.

    Returns
    -------
    results : dict  {model_name: metrics_dict}
    """
    print_section("A. REGRESSION — Flight Price Prediction")

    X_train, X_test, y_train, y_test, encoders, scaler = prepare_flight_regression_data(flights)
    feature_names = list(X_train.columns)

    mlflow.set_experiment("flight_price_regression")
    results = {}
    best_r2 = -np.inf
    best_model = None
    best_name  = ""

    # ── A1. Linear Regression ────────────────────────────────────────────────
    with mlflow.start_run(run_name="LinearRegression"):
        lr = LinearRegression()
        lr.fit(X_train, y_train)
        y_pred = lr.predict(X_test)
        m = regression_metrics(y_test, y_pred, "LinearRegression")

        mlflow.log_params({"model": "LinearRegression"})
        mlflow.log_metrics(m)
        mlflow.sklearn.log_model(lr, "model")
        results["LinearRegression"] = m
        logger.info("Linear Regression → R²: %.4f", m["r2"])

        if m["r2"] > best_r2:
            best_r2, best_model, best_name = m["r2"], lr, "LinearRegression"

    # ── A2. Random Forest Regressor ──────────────────────────────────────────
    with mlflow.start_run(run_name="RandomForestRegressor"):
        # Param grid kept small (2x3x2 = 12 combos) so GridSearchCV stays fast
        # on a laptop; n_estimators capped at 200 since gains beyond that were
        # marginal in earlier exploratory runs (see notebooks/01_eda...).
        rf_params = {
            "n_estimators" : [100, 200],
            "max_depth"    : [10, 20, None],
            "min_samples_split": [2, 5],
        }
        rf = RandomForestRegressor(random_state=42, n_jobs=-1)
        # cv=3 (not 5) — trades a little variance for much faster search given
        # the dataset size (~270k flight rows).
        gs_rf = GridSearchCV(rf, rf_params, cv=3, scoring="r2", n_jobs=-1, verbose=0)
        gs_rf.fit(X_train, y_train)
        best_rf   = gs_rf.best_estimator_
        y_pred_rf = best_rf.predict(X_test)
        m = regression_metrics(y_test, y_pred_rf, "RandomForestRegressor")

        mlflow.log_params(gs_rf.best_params_)
        mlflow.log_metrics(m)
        mlflow.sklearn.log_model(best_rf, "model")
        results["RandomForestRegressor"] = m
        logger.info("Random Forest → Best params: %s | R²: %.4f", gs_rf.best_params_, m["r2"])

        if m["r2"] > best_r2:
            best_r2, best_model, best_name = m["r2"], best_rf, "RandomForestRegressor"

        # Feature importance
        fi = feature_importance_df(best_rf, feature_names)
        logger.info("Top features:\n%s", fi.head(5).to_string(index=False))

    # ── A3. XGBoost Regressor ─────────────────────────────────────────────────
    with mlflow.start_run(run_name="XGBoostRegressor"):
        # learning_rate + n_estimators searched together since they trade off
        # against each other; subsample < 1.0 included to reduce overfitting
        # risk on the dense flight-route features.
        xgb_params = {
            "n_estimators"      : [100, 200],
            "max_depth"         : [4, 6],
            "learning_rate"     : [0.05, 0.1],
            "subsample"         : [0.8, 1.0],
        }
        xgb = XGBRegressor(random_state=42, n_jobs=-1, verbosity=0)
        gs_xgb = GridSearchCV(xgb, xgb_params, cv=3, scoring="r2", n_jobs=-1, verbose=0)
        gs_xgb.fit(X_train, y_train)
        best_xgb   = gs_xgb.best_estimator_
        y_pred_xgb = best_xgb.predict(X_test)
        m = regression_metrics(y_test, y_pred_xgb, "XGBoostRegressor")

        mlflow.log_params(gs_xgb.best_params_)
        mlflow.log_metrics(m)
        mlflow.xgboost.log_model(best_xgb, "model")
        results["XGBoostRegressor"] = m
        logger.info("XGBoost → Best params: %s | R²: %.4f", gs_xgb.best_params_, m["r2"])

        if m["r2"] > best_r2:
            best_r2, best_model, best_name = m["r2"], best_xgb, "XGBoostRegressor"

    # ── Save best model and preprocessing artifacts ───────────────────────────
    # Only the single best-R2 model (and its encoders/scaler) is persisted to
    # /models, since the Flask API and Streamlit app only ever serve one
    # "production" regressor at a time. The other runs remain queryable in
    # MLflow for comparison/audit purposes.
    logger.info("\nBest regression model: %s (R²=%.4f)", best_name, best_r2)
    save_model(best_model, "flight_price_model")
    save_artifact(encoders, "flight_encoders")
    save_artifact(scaler,   "flight_scaler")

    # Summary table
    summary = pd.DataFrame(results).T
    print("\nRegression Model Comparison:")
    print(summary.to_string())

    return results


# ==============================================================================
# B. CLASSIFICATION — Gender Prediction
# ==============================================================================

def train_classification_models(users: pd.DataFrame, flights: pd.DataFrame, hotels: pd.DataFrame) -> dict:
    """
    Train Logistic Regression and Random Forest Classifier for gender prediction.
    Log experiments to MLflow.

    Returns
    -------
    results : dict  {model_name: metrics_dict}
    """
    print_section("B. CLASSIFICATION — Gender Prediction")

    X_train, X_test, y_train, y_test, encoders, scaler = prepare_classification_data(users, flights, hotels)

    mlflow.set_experiment("gender_classification")
    results = {}
    best_f1    = -np.inf
    best_model = None
    best_name  = ""

    # f1_weighted is used as the selection metric (instead of accuracy) because
    # the gender classes in this dataset are not perfectly balanced — accuracy
    # alone could be misleadingly high for a model that just predicts the
    # majority class.

    # ── B1. Logistic Regression ───────────────────────────────────────────────
    with mlflow.start_run(run_name="LogisticRegression"):
        lr_params = {"C": [0.01, 0.1, 1, 10], "max_iter": [500]}
        lr = LogisticRegression(random_state=42, solver="lbfgs")
        gs_lr = GridSearchCV(lr, lr_params, cv=5, scoring="f1_weighted", n_jobs=-1)
        gs_lr.fit(X_train, y_train)
        best_lr  = gs_lr.best_estimator_
        y_pred   = best_lr.predict(X_test)
        m = classification_metrics(y_test, y_pred, "LogisticRegression")

        mlflow.log_params(gs_lr.best_params_)
        mlflow.log_metrics(m)
        mlflow.sklearn.log_model(best_lr, "model")
        results["LogisticRegression"] = m

        if m["f1"] > best_f1:
            best_f1, best_model, best_name = m["f1"], best_lr, "LogisticRegression"

    # ── B2. Random Forest Classifier ──────────────────────────────────────────
    with mlflow.start_run(run_name="RandomForestClassifier"):
        rf_params = {
            "n_estimators": [100, 200],
            "max_depth"   : [5, 10, None],
        }
        rfc = RandomForestClassifier(random_state=42, n_jobs=-1)
        gs_rfc = GridSearchCV(rfc, rf_params, cv=5, scoring="f1_weighted", n_jobs=-1)
        gs_rfc.fit(X_train, y_train)
        best_rfc = gs_rfc.best_estimator_
        y_pred   = best_rfc.predict(X_test)
        m = classification_metrics(y_test, y_pred, "RandomForestClassifier")

        mlflow.log_params(gs_rfc.best_params_)
        mlflow.log_metrics(m)
        mlflow.sklearn.log_model(best_rfc, "model")
        results["RandomForestClassifier"] = m

        if m["f1"] > best_f1:
            best_f1, best_model, best_name = m["f1"], best_rfc, "RandomForestClassifier"

    # ── Save best model ───────────────────────────────────────────────────────
    logger.info("\nBest classification model: %s (F1=%.4f)", best_name, best_f1)
    save_model(best_model, "gender_classifier")
    save_artifact(encoders, "gender_encoders")
    save_artifact(scaler,   "gender_scaler")

    summary = pd.DataFrame(results).T
    print("\nClassification Model Comparison:")
    print(summary.to_string())

    return results


# ==============================================================================
# C. RECOMMENDATION SYSTEM — Hotel Recommendation
# ==============================================================================


def train_recommendation_model(hotels: pd.DataFrame, users: pd.DataFrame) -> HotelRecommender:
    """
    Build and save the hotel recommendation model.
    """
    print_section("C. RECOMMENDATION — Hotel Recommendation System")

    rec_df = prepare_recommendation_data(hotels, users)
    recommender = HotelRecommender().fit(rec_df)

    # Quick sanity check
    sample_user = rec_df["userCode"].iloc[0]
    recs = recommender.recommend_hybrid(sample_user, top_n=3)
    logger.info("Sample recommendations for user %d: %s", sample_user, [r["hotel_name"] for r in recs])

    save_artifact(recommender, "hotel_recommender")
    save_artifact(rec_df,      "recommendation_data")

    mlflow.set_experiment("hotel_recommendation")
    with mlflow.start_run(run_name="HotelRecommender_Hybrid"):
        mlflow.log_param("method", "hybrid_collaborative_content")
        mlflow.log_param("num_users", len(recommender.user_list))
        mlflow.log_param("num_hotels", len(recommender.hotel_list))
        mlflow.log_metric("user_item_matrix_density",
            float((recommender.user_item_matrix > 0).sum().sum()) /
            float(recommender.user_item_matrix.size)
        )

    print(f"\nRecommender trained. Users={len(recommender.user_list)}, Hotels={len(recommender.hotel_list)}")
    return recommender


# ==============================================================================
# MAIN — Run all training
# ==============================================================================

if __name__ == "__main__":
    print_section("TRAVEL ML PROJECT — Full Training Pipeline")

    # Load raw data
    flights, hotels, users = load_datasets()

    # A. Regression
    reg_results  = train_regression_models(flights)

    # B. Classification
    clf_results  = train_classification_models(users, flights, hotels)

    # C. Recommendation
    recommender  = train_recommendation_model(hotels, users)

    print_section("ALL MODELS TRAINED SUCCESSFULLY")
    print("Regression Results  :", reg_results)
    print("Classification Results:", clf_results)
