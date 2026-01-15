from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd

class DatetimeTransformer(BaseEstimator, TransformerMixin):
    """Convert specified string columns to datetime."""

    def __init__(self, columns=None, fmt="%H:%M"):
        """
        Args:
            columns (list): Columns to convert to datetime.
            fmt (str): Optional datetime format, e.g., "%H:%M".
        """
        self.columns = columns
        self.fmt = fmt

    def fit(self, X, y=None):
        """Check that columns exist."""
        self.feature_names_in_ = X.columns.tolist()

        if self.columns is None:
            raise ValueError("DatetimeTransformer - columns not provided")

        missing = [col for col in self.columns if col not in X.columns]
        if missing:
            raise ValueError(f"DatetimeTransformer - columns not found: {missing}")

        return self

    def transform(self, X):
        """Convert selected columns to datetime."""
        X_copy = X.copy()

        for col in self.columns:
            X_copy[col] = pd.to_datetime(
                X_copy[col],
                format=self.fmt,
                errors="coerce"   # invalid values → NaT
            )

        return X_copy

    def get_feature_names_out(self, input_features=None):
        """Return feature names unchanged."""
        if input_features is None:
            input_features = self.feature_names_in_
        return list(input_features)
