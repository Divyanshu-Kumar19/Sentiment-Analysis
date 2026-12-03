# updated model evaluation

import numpy as np
import pandas as pd
import pickle
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import logging
import mlflow
import mlflow.sklearn
import dagshub
import yaml

dagshub.init(
    repo_owner="Divyanshu-Kumar19",
    repo_name="mlops-mini-project",
    mlflow=True,
)

# logging configuration
logger = logging.getLogger('model_evaluation')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('model_evaluation_errors.log')
file_handler.setLevel('ERROR')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def load_model(file_path: str):
    """Load the trained model from a file."""
    try:
        with open(file_path, 'rb') as file:
            model = pickle.load(file)
        logger.debug('Model loaded from %s', file_path)
        return model
    except FileNotFoundError:
        logger.error('File not found: %s', file_path)
        raise
    except Exception as e:
        logger.error('Unexpected error occurred while loading the model: %s', e)
        raise

def load_data(file_path: str) -> pd.DataFrame:
    """Load data from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        logger.debug('Data loaded from %s', file_path)
        return df
    except pd.errors.ParserError as e:
        logger.error('Failed to parse the CSV file: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error occurred while loading the data: %s', e)
        raise

def load_params(file_path: str) -> dict:
    """Load pipeline parameters from YAML."""
    try:
        with open(file_path, 'r') as file:
            params = yaml.safe_load(file)
        if not isinstance(params, dict):
            raise ValueError(f'Expected a YAML mapping in {file_path}')
        return params
    except (FileNotFoundError, yaml.YAMLError, ValueError) as e:
        logger.error('Failed to load parameters from %s: %s', file_path, e)
        raise

def log_pipeline_params(params: dict) -> None:
    """Log nested pipeline parameters to the active MLflow run."""
    for section, section_params in params.items():
        for param_name, param_value in section_params.items():
            mlflow.log_param(f'{section}.{param_name}', param_value)

def evaluate_model(clf, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Evaluate the model and return the evaluation metrics."""
    try:
        y_pred = clf.predict(X_test)
        y_pred_proba = clf.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)

        metrics_dict = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'auc': auc
        }
        logger.debug('Model evaluation metrics calculated')
        return metrics_dict
    except Exception as e:
        logger.error('Error during model evaluation: %s', e)
        raise

def save_metrics(metrics: dict, file_path: str) -> None:
    """Save the evaluation metrics to a JSON file."""
    try:
        with open(file_path, 'w') as file:
            json.dump(metrics, file, indent=4)
        logger.debug('Metrics saved to %s', file_path)
    except Exception as e:
        logger.error('Error occurred while saving the metrics: %s', e)
        raise

def save_model_info(run_id: str, model_id: str, file_path: str) -> None:
    """Save the run and logged-model IDs to a JSON file."""
    try:
        model_info = {'run_id': run_id, 'model_id': model_id}
        with open(file_path, 'w') as file:
            json.dump(model_info, file, indent=4)
        logger.debug('Model info saved to %s', file_path)
    except Exception as e:
        logger.error('Error occurred while saving the model info: %s', e)
        raise

def main():
    mlflow.set_experiment("dvc-pipeline")
    with mlflow.start_run() as run:  # Start an MLflow run
        try:
            clf = load_model('./models/model.pkl')
            test_data = load_data('./data/processed/test_bow.csv')
            
            X_test = test_data.iloc[:, :-1].values
            y_test = test_data.iloc[:, -1].values

            metrics = evaluate_model(clf, X_test, y_test)
            
            save_metrics(metrics, 'reports/metrics.json')
            
            # Log metrics to MLflow
            for metric_name, metric_value in metrics.items():
                mlflow.log_metric(metric_name, metric_value)
            
            # Log pipeline configuration alongside estimator parameters.
            pipeline_params = load_params('params.yaml')
            log_pipeline_params(pipeline_params)

            # Log model parameters to MLflow
            if hasattr(clf, 'get_params'):
                model_params = clf.get_params()
                for param_name, param_value in model_params.items():
                    mlflow.log_param(param_name, param_value)
            
            # Log model to MLflow
            logged_model = mlflow.sklearn.log_model(clf, name="model")
            
            # Save model info
            save_model_info(
                run.info.run_id,
                logged_model.model_id,
                'reports/experiment_info.json',
            )
            
            # Log the metrics file to MLflow
            mlflow.log_artifact('reports/metrics.json')

            # Log the model info file to MLflow
            mlflow.log_artifact('reports/experiment_info.json')

            # Log the evaluation errors log file to MLflow
            mlflow.log_artifact('model_evaluation_errors.log')
        except Exception:
            logger.exception('Failed to complete the model evaluation process')
            raise

if __name__ == '__main__':
    main()