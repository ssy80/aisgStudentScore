from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd

class TuitionTransformer(BaseEstimator, TransformerMixin):
    """Clean the 'tuition' feature:
       - Convert 'y' → 'yes'
       - Convert 'n' → 'no'
       - Case-insensitive
    """

    def __init__(self, column_name="tuition"):
        self.column_name = column_name

    def fit(self, X, y=None):
        """Store feature names and check column exists."""
        self.feature_names_in_ = X.columns.tolist()

        if self.column_name not in X.columns:
            raise ValueError(f"TuitionTransformer - missing column: {self.column_name}")

        return self

    def transform(self, X):
        """Clean the tuition column."""
        X_copy = X.copy()

        col = X_copy[self.column_name]#.astype(str).str.lower().str.strip()

        # Standardize values
        col = col.replace({
            "y": "yes",
            "n": "no"
        })

        X_copy[self.column_name] = col

        return X_copy

    def get_feature_names_out(self, input_features=None):
        """Return features unchanged."""
        if input_features is None:
            input_features = self.feature_names_in_
        return input_features
