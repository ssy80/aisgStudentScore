from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
import numpy as np

class AgeTransformer(BaseEstimator, TransformerMixin):
    """Clean the 'age' feature:
       - Convert negative age values to positive.
       - Add 10 to ages under 10 (after fixing negatives).
    """

    def __init__(self, column_name="age"):
        self.column_name = column_name

    def fit(self, X, y=None):
        """Check column exists and store input feature names."""
        self.feature_names_in_ = X.columns.tolist()

        if self.column_name not in X.columns:
            raise ValueError(f"AgeTransformer - missing column: {self.column_name}")

        return self

    def transform(self, X):
        """Clean the age column."""
        X_copy = X.copy()

        age_series = X_copy[self.column_name]

        # 1. Convert negative ages to positive
        age_fixed = age_series.abs()

        # 2. Add 10 to ages under 10
        age_fixed = age_fixed.where(age_fixed >= 10, age_fixed + 10)

        # Assign cleaned age
        X_copy[self.column_name] = age_fixed

        return X_copy

    def get_feature_names_out(self, input_features=None):
        """Return feature names."""
        if input_features is None:
            input_features = self.feature_names_in_
        return input_features
