"""
Feature selection utilities based on correlation with the target variable.
"""

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_top_correlated_features(df: pd.DataFrame, target_col: str = "target", top_n: int = 15) -> list:
    """
    Select the top N features most correlated (by absolute value) with the target.

    Args:
        df (pd.DataFrame): Input dataframe including the target column.
        target_col (str): Name of the target column.
        top_n (int): Number of top features to return.

    Returns:
        list: Names of the top N correlated feature columns (target excluded).
    """
    corr_with_target = df.corr(numeric_only=True)[target_col].abs()
    corr_with_target = corr_with_target.sort_values(ascending=False)

    top_features = corr_with_target.drop(target_col).head(top_n)
    selected_features = top_features.index.tolist()

    logger.info(f"Selected top {top_n} features: {selected_features}")

    return selected_features
