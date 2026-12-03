import os

import dagshub
import mlflow
from dotenv import load_dotenv


DAGSHUB_OWNER = "Divyanshu-Kumar19"
DAGSHUB_REPOSITORY = "mlops-mini-project"
MLFLOW_TRACKING_URI = (
    f"https://dagshub.com/{DAGSHUB_OWNER}/{DAGSHUB_REPOSITORY}.mlflow"
)


def configure_mlflow() -> None:
    load_dotenv()
    token = os.environ.get("DAGSHUB_PAT", "").strip()
    if not token:
        raise EnvironmentError(
            "DAGSHUB_PAT is required. Set it in the environment or local .env file."
        )
    if any(character.isspace() for character in token):
        raise ValueError("DAGSHUB_PAT must be a single-line token.")

    os.environ["DAGSHUB_USER_TOKEN"] = token
    os.environ["MLFLOW_TRACKING_USERNAME"] = DAGSHUB_OWNER
    os.environ["MLFLOW_TRACKING_PASSWORD"] = token
    dagshub.auth.add_app_token(token)
    dagshub.init(
        repo_owner=DAGSHUB_OWNER,
        repo_name=DAGSHUB_REPOSITORY,
        mlflow=True,
    )
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
