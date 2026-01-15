from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd

class TotalSleepTransformer(BaseEstimator, TransformerMixin):
    """Compute total sleep based on existing datetime64 sleep & wake columns."""

    def __init__(self, sleep_col="sleep_time", wake_col="wake_time"):
        self.sleep_col = sleep_col
        self.wake_col = wake_col

    def fit(self, X, y=None):
        """Check columns exist."""
        self.feature_names_in_ = X.columns.tolist()

        missing = [c for c in [self.sleep_col, self.wake_col] if c not in X.columns]
        if missing:
            raise ValueError(f"SleepDurationTransformer - missing columns: {missing}")

        return self

    def transform(self, X):
        """Compute total sleep duration in hours from existing datetime columns."""
        X_copy = X.copy()

        sleep_dt = X_copy[self.sleep_col]
        wake_dt = X_copy[self.wake_col]

        # Handle crossing midnight by adding 1 day when wake < sleep
        wake_dt_adj = wake_dt.where(wake_dt >= sleep_dt, wake_dt + pd.Timedelta(days=1))

        X_copy["total_sleep"] = (wake_dt_adj - sleep_dt).dt.total_seconds() / 3600.0

        return X_copy

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = self.feature_names_in_

        return list(input_features) + ["total_sleep"]
