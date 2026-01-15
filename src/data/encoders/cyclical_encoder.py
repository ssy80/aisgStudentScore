from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class CyclicalEncoder(BaseEstimator, TransformerMixin):
    """Encode cyclical features using sine and cosine transforms."""

    def __init__(self, columns_period_map=None, drop_original=True):
        """
        Args:
            columns_period_map (dict): {column_name: period}
                                       e.g. {'sleep_time': 24, 'wake_time': 24}
        """
        self.columns_period_map = columns_period_map
        self.drop_original = drop_original
        self.added_features_ = []

    def fit(self, X, y=None):
        """Fit the encoder and record feature names."""
        self.feature_names_in_ = X.columns.tolist()
        self.added_features_ = [f"{col}_{suffix}" for col in self.columns_period_map for suffix in ['sin', 'cos']]

        return self

    '''def transform(self, X):
        """Transform columns into sine and cosine encoded features."""
        X_copy = X.copy()
        for col, period in self.columns_period_map.items():
            if col in X_copy.columns:
                X_copy[f"{col}_sin"] = np.sin(2 * np.pi * X_copy[col] / period)
                X_copy[f"{col}_cos"] = np.cos(2 * np.pi * X_copy[col] / period)
        return X_copy'''

    def transform(self, X):
        """Create hour columns if datetime, then generate cyclical sin/cos."""
        X_copy = X.copy()

        for col, period in self.columns_period_map.items():

            values = X_copy[col]

            # convert datetime to hour-of-day (float)
            if np.issubdtype(values.dtype, np.datetime64):
                values = values.dt.hour + values.dt.minute / 60.0

            # cyclical encoding
            X_copy[f"{col}_sin"] = np.sin(2 * np.pi * values / period)
            X_copy[f"{col}_cos"] = np.cos(2 * np.pi * values / period)

            if self.drop_original:
                X_copy = X_copy.drop(columns=[col])

        return X_copy


    '''def get_feature_names_out(self, input_features=None):
        """Return original and new encoded feature names."""
        if input_features is None:
            input_features = getattr(self, "feature_names_in_", [])
        return list(input_features) + self.added_features_'''

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = self.feature_names_in_

        # if dropping original, remove them from output list
        if self.drop_original:
            input_features = [f for f in input_features if f not in self.columns_period_map]

        return list(input_features) + self.added_features_

