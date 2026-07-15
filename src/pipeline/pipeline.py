"""
End-to-end pipeline orchestrator for the Breast Cancer classification
project. Wires together data loading, preprocessing, feature selection,
training, evaluation, model persistence, and (optionally) MLflow tracking.
"""

from pathlib import Path

from src.data.load_data import check_data_quality, load_data
from src.data.preprocessing import (
    add_diagnosis_column,
    encode_target,
    save_processed_data,
    scale_features,
)
from src.features.feature_selection import get_top_correlated_features
from src.models.evaluate import print_detailed_report
from src.models.save_load import save_model
from src.models.train_models import get_models, split_data, train_and_evaluate
from src.utils.config_loader import load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_pipeline(config_path: str | Path = None) -> dict:
    """
    Run the full training pipeline end to end.

    Args:
        config_path (str | Path, optional): Path to config.yaml. Defaults
            to the project's config/config.yaml.

    Returns:
        dict: Summary containing model results, best model name, and
              detailed evaluation of the best model.
    """
    config = load_config(config_path) if config_path else load_config()

    data_cfg = config["data"]
    prep_cfg = config["preprocessing"]
    feat_cfg = config["feature_selection"]
    model_cfg = config["models"]
    mlflow_cfg = config.get("mlflow", {})

    # 1. Load & inspect data
    raw_path = resolve_path(data_cfg["raw_dir"]) / data_cfg["raw_filename"]
    df = load_data(save_raw_path=raw_path)
    check_data_quality(df)

    # 2. Preprocessing
    df = encode_target(df, target_col=data_cfg["target_column"])
    df = add_diagnosis_column(
        df, target_col=data_cfg["target_column"], diagnosis_col=data_cfg["diagnosis_column"]
    )

    processed_path = resolve_path(data_cfg["processed_dir"]) / data_cfg["processed_filename"]
    save_processed_data(df, processed_path)

    # 3. Feature selection
    selected_features = get_top_correlated_features(
        df, target_col=data_cfg["target_column"], top_n=feat_cfg["top_n"]
    )
    logger.info(f"Top selected features: {selected_features}")

    # 4. Train / test split
    X = df[selected_features]
    y = df[data_cfg["target_column"]]

    if prep_cfg.get("scale_features", True):
        X, scaler = scale_features(X)
        save_model(scaler, resolve_path(model_cfg["save_dir"]) / model_cfg["scaler_filename"])

    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=prep_cfg["test_size"], random_state=config["project"]["random_state"]
    )

    # 5. Train & evaluate candidate models
    models = get_models(model_cfg.get("hyperparameters"))

    use_mlflow = mlflow_cfg.get("enabled", False)
    if use_mlflow:
        import mlflow

        tracking_uri = mlflow_cfg["tracking_uri"]
        if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith("sqlite:////"):
            # Resolve relative sqlite path against the project root.
            db_relative = tracking_uri.replace("sqlite:///", "", 1)
            db_path = resolve_path(db_relative)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            tracking_uri = f"sqlite:///{db_path}"

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(mlflow_cfg["experiment_name"])

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)
        results[name] = accuracy
        logger.info(f"{name}: accuracy={accuracy:.4f}")

        if use_mlflow:
            with mlflow.start_run(run_name=name):
                mlflow.log_params({"model": name})
                mlflow.log_metric("accuracy", accuracy)

    # 6. Detailed report for the best-performing model
    best_model_name = max(results, key=results.get)
    best_model = models[best_model_name]
    logger.info(f"Best model: {best_model_name}")

    detailed_report = print_detailed_report(best_model, X_test, y_test)

    # 7. Persist the best model
    save_model(best_model, resolve_path(model_cfg["save_dir"]) / model_cfg["best_model_filename"])

    return {
        "results": results,
        "best_model_name": best_model_name,
        "detailed_report": detailed_report,
        "selected_features": selected_features,
    }
