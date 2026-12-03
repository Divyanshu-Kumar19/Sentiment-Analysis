# promote model

import mlflow

from src.mlflow_tracking import configure_mlflow


def promote_model():
    configure_mlflow()
    client = mlflow.MlflowClient()
    model_name = "my_model"
    candidate = client.get_model_version_by_alias(model_name, "candidate")
    client.set_registered_model_alias(
        model_name, "champion", candidate.version
    )
    print(f"Model version {candidate.version} promoted to champion.")

if __name__ == "__main__":
    promote_model()
