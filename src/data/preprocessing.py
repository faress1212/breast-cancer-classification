"""
Preprocessing utilities for the Breast Cancer classification project:
target encoding, human-readable labels, and feature scaling.
"""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.utils.logger import get_logger

logger = get_logger(__name__)


def encode_target(df: pd.DataFrame, target_col: str = "target") -> pd.DataFrame:
    """
    Ensure the target column is label-encoded (numeric).

    Args:
        df (pd.DataFrame): Dataframe containing the target column.
        target_col (str): Name of the target column.

    Returns:
        pd.DataFrame: Dataframe with an encoded target column.
    """
    df = df.copy()
    encoder = LabelEncoder()
    df[target_col] = encoder.fit_transform(df[target_col])
    return df


def add_diagnosis_column(
    df: pd.DataFrame, target_col: str = "target", diagnosis_col: str = "diagnosis"
) -> pd.DataFrame:
    """
    Add a human-readable diagnosis column derived from the numeric target.

    Args:
        df (pd.DataFrame): Dataframe containing the target column.
        target_col (str): Name of the numeric target column.
        diagnosis_col (str): Name of the new human-readable column.

    Returns:
        pd.DataFrame: Dataframe with the added diagnosis column
                      ("Malignant" / "Benign").
    """
    df = df.copy()
    df[diagnosis_col] = df[target_col].map({0: "Malignant", 1: "Benign"})
    return df


def scale_features(X: pd.DataFrame, scaler: StandardScaler | None = None):
    """
    Standardize numeric features using StandardScaler.

    Args:
        X (pd.DataFrame): Feature matrix.
        scaler (StandardScaler, optional): A pre-fitted scaler. If None,
            a new scaler is fit on X.

    Returns:
        tuple[pd.DataFrame, StandardScaler]: Scaled feature matrix
            (with original column names) and the fitted scaler.
    """
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    return X_scaled_df, scaler


def save_processed_data(df: pd.DataFrame, save_path: str | Path) -> None:
    """
    Save the processed dataframe to disk.

    Args:
        df (pd.DataFrame): Processed dataframe.
        save_path (str | Path): Destination CSV path.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    logger.info(f"Processed data saved to {save_path}")
