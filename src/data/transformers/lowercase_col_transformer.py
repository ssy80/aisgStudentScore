from sklearn.base import BaseEstimator, TransformerMixin

class LowercaseColumnNamesTransformer(BaseEstimator, TransformerMixin):
    """Convert column names to lowercase."""

    def __init__(self):
        """No arguments needed."""
        pass

    def fit(self, X, y=None):
        """Record original feature names."""
        self.feature_names_in_ = X.columns.tolist()
        return self

    def transform(self, X):
        """Convert all column names to lowercase."""
        X_copy = X.copy()
        X_copy.columns = [col.lower() for col in X_copy.columns]
        return X_copy

    def get_feature_names_out(self, input_features=None):
        """Return lowercase feature names."""
        if input_features is None:
            input_features = getattr(self, "feature_names_in_", [])
        return [col.lower() for col in input_features]
