"""
Model training and comparison utilities for the Breast Cancer
classification task.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_models(hyperparameters: dict | None = None) -> dict:
    """
    Build the dictionary of candidate classification models.

    Args:
        hyperparameters (dict, optional): Per-model hyperparameters loaded
            from config.yaml (keys: logistic_regression, knn, decision_tree,
            random_forest, svm).

    Returns:
        dict: Mapping of model name -> unfitted scikit-learn estimator.
    """
    hp = hyperparameters or {}

    return {
        "Logistic Regression": LogisticRegression(**hp.get("logistic_regression", {"max_iter": 1000})),
        "KNN": KNeighborsClassifier(**hp.get("knn", {})),
        "Decision Tree": DecisionTreeClassifier(**hp.get("decision_tree", {"random_state": 42})),
        "Random Forest": RandomForestClassifier(**hp.get("random_forest", {"random_state": 42})),
        "SVM": SVC(**hp.get("svm", {"probability": True})),
    }


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42):
    """
    Split features and target into train/test sets.

    Args:
        X (pd.DataFrame): Feature matrix.
        y (pd.Series): Target vector.
        test_size (float): Proportion of the dataset to include in the test split.
        random_state (int): Random seed for reproducibility.

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def train_and_evaluate(models: dict, X_train, X_test, y_train, y_test) -> dict:
    """
    Fit each model and compute its accuracy on the test set.

    Args:
        models (dict): Mapping of model name -> unfitted estimator.
        X_train, X_test, y_train, y_test: Train/test split data.

    Returns:
        dict: Mapping of model name -> accuracy score.
    """
    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        results[name] = accuracy
        logger.info(f"{name}: accuracy={accuracy:.4f}")

    return results
