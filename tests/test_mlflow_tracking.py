import os
import unittest
from unittest.mock import patch

from src.mlflow_tracking import (
    MLFLOW_TRACKING_URI,
    configure_mlflow,
)


class MlflowTrackingTests(unittest.TestCase):
    @patch("src.mlflow_tracking.load_dotenv")
    def test_requires_dagshub_token(self, load_dotenv):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(EnvironmentError, "DAGSHUB_PAT"):
                configure_mlflow()
        load_dotenv.assert_called_once_with()

    @patch("src.mlflow_tracking.load_dotenv")
    def test_rejects_multiline_or_spaced_token(self, load_dotenv):
        with patch.dict(os.environ, {"DAGSHUB_PAT": "invalid token"}):
            with self.assertRaisesRegex(ValueError, "single-line token"):
                configure_mlflow()

    @patch("src.mlflow_tracking.mlflow.set_tracking_uri")
    @patch("src.mlflow_tracking.dagshub.init")
    @patch("src.mlflow_tracking.dagshub.auth.add_app_token")
    @patch("src.mlflow_tracking.load_dotenv")
    def test_configures_project_tracking(
        self, load_dotenv, add_app_token, dagshub_init, set_tracking_uri
    ):
        with patch.dict(os.environ, {"DAGSHUB_PAT": " \ntest-token\r\n"}):
            configure_mlflow()
            self.assertEqual(os.environ["DAGSHUB_USER_TOKEN"], "test-token")
            self.assertEqual(
                os.environ["MLFLOW_TRACKING_USERNAME"],
                "Divyanshu-Kumar19",
            )
            self.assertEqual(
                os.environ["MLFLOW_TRACKING_PASSWORD"], "test-token"
            )

        load_dotenv.assert_called_once_with()
        add_app_token.assert_called_once_with("test-token")
        dagshub_init.assert_called_once_with(
            repo_owner="Divyanshu-Kumar19",
            repo_name="mlops-mini-project",
            mlflow=True,
        )
        set_tracking_uri.assert_called_once_with(MLFLOW_TRACKING_URI)


if __name__ == "__main__":
    unittest.main()
