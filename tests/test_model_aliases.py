import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.promote_model import promote_model
from src.model.register_model import register_model


class ModelAliasTests(unittest.TestCase):
    @patch("src.model.register_model.mlflow.MlflowClient")
    @patch("src.model.register_model.mlflow.register_model")
    def test_registration_assigns_candidate_alias(
        self, register_model_mock, client_class
    ):
        register_model_mock.return_value = SimpleNamespace(version="4")
        client = client_class.return_value

        register_model("my_model", {"model_id": "logged-model-id"})

        register_model_mock.assert_called_once_with(
            "models:/logged-model-id", "my_model"
        )
        client.set_registered_model_alias.assert_called_once_with(
            "my_model", "candidate", "4"
        )

    @patch("scripts.promote_model.configure_mlflow")
    @patch("scripts.promote_model.mlflow.MlflowClient")
    def test_promotion_moves_champion_alias(
        self, client_class, configure_mlflow
    ):
        client = client_class.return_value
        client.get_model_version_by_alias.return_value = SimpleNamespace(
            version="4"
        )

        promote_model()

        configure_mlflow.assert_called_once_with()
        client.get_model_version_by_alias.assert_called_once_with(
            "my_model", "candidate"
        )
        client.set_registered_model_alias.assert_called_once_with(
            "my_model", "champion", "4"
        )


if __name__ == "__main__":
    unittest.main()
