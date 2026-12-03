# register model

import json
import mlflow
import logging
import dagshub

dagshub.init(
    repo_owner="Divyanshu-Kumar19",
    repo_name="mlops-mini-project",
    mlflow=True,
)

# logging configuration
logger = logging.getLogger('model_registration')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('model_registration_errors.log')
file_handler.setLevel('ERROR')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def load_model_info(file_path: str) -> dict:
    """Load the model info from a JSON file."""
    try:
        with open(file_path, 'r') as file:
            model_info = json.load(file)
        logger.debug('Model info loaded from %s', file_path)
        return model_info
    except FileNotFoundError:
        logger.error('File not found: %s', file_path)
        raise
    except Exception as e:
        logger.error('Unexpected error occurred while loading the model info: %s', e)
        raise

def register_model(model_name: str, model_info: dict):
    """Register the model to the MLflow Model Registry."""
    try:
        model_uri = f"models:/{model_info['model_id']}"
        
        # Register the model
        model_version = mlflow.register_model(model_uri, model_name)
        logger.debug(
            'Model %s version %s registered.',
            model_name,
            model_version.version,
        )
    except Exception as e:
        logger.error('Error during model registration: %s', e)
        raise

def main():
    model_info_path = 'reports/experiment_info.json'
    model_info = load_model_info(model_info_path)
    model_name = "my_model"
    register_model(model_name, model_info)

if __name__ == '__main__':
    main()