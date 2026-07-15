"""
Utilities to persist and reload trained models / scalers using joblib.
"""

from pathlib import Path
from typing import Any

import joblib

from src.utils.logger import get_logger

logger = get_logger(__name__)


def save_model(model: Any, save_path: str | Path) -> None:
    """
    Persist a fitted model (or scaler) to disk with joblib.

    Args:
        model: Fitted scikit-learn estimator or transformer.
        save_path (str | Path): Destination .pkl path.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, save_path)
    logger.info(f"Model saved to {save_path}")


def load_model(load_path: str | Path) -> Any:
    """
    Load a previously saved model (or scaler) from disk.

    Args:
        load_path (str | Path): Path to the .pkl file.

    Returns:
        Any: The deserialized model/transformer.
    """
    load_path = Path(load_path)
    if not load_path.exists():
        raise FileNotFoundError(f"Model file not found at: {load_path}")

    model = joblib.load(load_path)
    logger.info(f"Model loaded from {load_path}")
    return model
