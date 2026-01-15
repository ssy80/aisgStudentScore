import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score, max_error
)
import numpy as np
import os
from utils.helper import setup_logging, safe_get
import logging


class ModelEvaluator:
    """Evaluates a trained regression model and saves performance reports."""

    def __init__(self, config: dict):
        """
        Initialize the evaluator with configuration settings.

        Args:
            config (dict): Configuration dictionary containing evaluation options.
        """
        if config is None:
            raise ValueError("ModelEvaluator __init__: config cannot be None")

        self.config = config
        setup_logging()
        self.logger = logging.getLogger(self.__class__.__module__ + '.' + self.__class__.__name__)


    def evaluate_model(self, model, X_test, y_test):
        """
        Evaluate a trained regression model.

        Computes regression metrics such as MSE, RMSE, MAE, R2 and MAX ERROR.

        Args:
            model: Trained model to evaluate.
            X_test (pd.DataFrame): Test features.
            y_test (pd.Series): True test values.

        Returns:
            dict: metrics_dict
        """
        # Predictions
        # Predictions
        y_pred = model.predict(X_test)

        #y_pred = model.predict(X_test)
        #y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None

        # Compute metrics
        metrics = {}
        evaluation_metrics = safe_get(self.config, 'evaluation', 'metrics', required=True)

        if 'neg_mean_squared_error' in evaluation_metrics:
            metrics['neg_mean_squared_error'] = -1 * mean_squared_error(y_test, y_pred)
        if 'neg_root_mean_squared_error' in evaluation_metrics:
            metrics['neg_root_mean_squared_error'] = -1 * np.sqrt(mean_squared_error(y_test, y_pred))
        if 'neg_mean_absolute_error' in evaluation_metrics:
            metrics['neg_mean_absolute_error'] = -1 * mean_absolute_error(y_test, y_pred)
        if 'r2' in evaluation_metrics:
            metrics['r2'] = r2_score(y_test, y_pred)
        if 'max_error' in evaluation_metrics:
            metrics['max_error'] = max_error(y_test, y_pred)

        self.logger.info(f"Evaluation metrics: {metrics}")
        self.logger.info("Model evaluation completed")

        # Save reports
        save_reports = safe_get(self.config, 'evaluation', 'save_reports', required=True)
        if save_reports:
            self.save_evaluation_reports(metrics, y_test, y_pred)

        # Save reports if configured
        #save_reports = safe_get(self.config, 'evaluation', 'save_reports', required=True)

        # Generate reports
        #cm = confusion_matrix(y_test, y_pred)
        #class_report = classification_report(y_test, y_pred, output_dict=True)

        #self.logger.info("Model evaluation completed")

        # Save reports if configured
        #save_reports = safe_get(self.config, 'evaluation', 'save_reports', required=True)
        #if save_reports:
        #    self.save_evaluation_reports(metrics, cm, class_report, y_test, y_pred)

        return metrics

    '''def save_evaluation_reports(self, metrics, cm, class_report, y_test, y_pred):
        """
        Save metrics, classification report, and confusion matrix plot to files.

        Args:
            metrics (dict): Computed evaluation metrics.
            cm (np.ndarray): Confusion matrix.
            class_report (dict): Classification report dictionary.
            y_test (pd.Series): True test labels.
            y_pred (pd.Series): Predicted labels.
        """
        reports_path = safe_get(self.config, 'evaluation', 'reports_path', required=True)
        os.makedirs(reports_path, exist_ok=True)

        # Save metrics
        pd.DataFrame([metrics]).to_csv(f"{reports_path}/metrics.csv", index=False)

        # Save classification report
        pd.DataFrame(class_report).transpose().to_csv(f"{reports_path}/classification_report.csv")

        # Save confusion matrix plot
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig(f"{reports_path}/confusion_matrix.png")
        plt.close()

        self.logger.info(f"Evaluation reports saved to {reports_path}")'''

    def save_evaluation_reports(self, metrics, y_test, y_pred):
        """
        Save regression metrics and diagnostic plots.

        Args:
            metrics (dict): Computed evaluation metrics.
            y_test (pd.Series): True target values.
            y_pred (np.ndarray): Predicted values.
        """
        reports_path = safe_get(self.config, 'evaluation', 'reports_path', required=True)
        os.makedirs(reports_path, exist_ok=True)

        # Save metrics
        pd.DataFrame([metrics]).to_csv(f"{reports_path}/metrics.csv", index=False)

        # -------- Plot 1: Predictions vs True --------
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x=y_test, y=y_pred)
        plt.xlabel("True Values")
        plt.ylabel("Predicted Values")
        plt.title("Predicted vs True Values")
        plt.savefig(f"{reports_path}/prediction_vs_true.png")
        plt.close()

        # -------- Plot 2: Residuals --------
        residuals = y_test - y_pred

        plt.figure(figsize=(8, 6))
        sns.scatterplot(x=y_pred, y=residuals)
        plt.axhline(0, color='red', linestyle='--')
        plt.xlabel("Predicted Values")
        plt.ylabel("Residuals")
        plt.title("Residual Plot")
        plt.savefig(f"{reports_path}/residual_plot.png")
        plt.close()

        self.logger.info(f"Regression evaluation reports saved to {reports_path}")

