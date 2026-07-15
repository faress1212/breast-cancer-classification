"""
Data loading and data-quality checking utilities for the
Breast Cancer classification project.
"""

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_data(save_raw_path: str | Path | None = None) -> pd.DataFrame:
    """
    Load the Breast Cancer Wisconsin dataset from scikit-learn as a DataFrame.
    Optionally persist a raw copy to disk (data/raw/) for reproducibility.

    Args:
        save_raw_path (str | Path, optional): If provided, save the raw
            dataframe as CSV to this path.

    Returns:
        pd.DataFrame: Raw dataset including the 'target' column
                      (0 = malignant, 1 = benign as encoded by sklearn).
    """
    dataset = load_breast_cancer(as_frame=True)
    df = dataset.frame

    logger.info(f"Loaded dataset with shape {df.shape}")

    if save_raw_path:
        save_raw_path = Path(save_raw_path)
        save_raw_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_raw_path, index=False)
        logger.info(f"Raw data saved to {save_raw_path}")

    return df


def check_data_quality(df: pd.DataFrame) -> dict:
    """
    Log and return basic data quality checks: shape, missing values, duplicates.

    Args:
        df (pd.DataFrame): Input dataframe.

    Returns:
        dict: Summary of data quality checks.
    """
    missing = df.isnull().sum()
    duplicates = df.duplicated().sum()

    logger.info(f"Shape: {df.shape}")
    logger.info(f"Total missing values: {missing.sum()}")
    logger.info(f"Duplicate rows: {duplicates}")

    return {
        "shape": df.shape,
        "missing_values": missing[missing > 0].to_dict(),
        "duplicate_rows": int(duplicates),
    }
