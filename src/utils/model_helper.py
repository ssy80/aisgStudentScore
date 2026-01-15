from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVC
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression   


def get_base_model_class(algorithm: str) -> object:
    """Return the model class for a given algorithm name."""
    
    model_map = {
        'linear_regression': LinearRegression,
        'random_forest': RandomForestRegressor,
        'lightgbm': LGBMRegressor,
        'xgboost': XGBRegressor
    }

    if algorithm not in model_map:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    return model_map[algorithm]
