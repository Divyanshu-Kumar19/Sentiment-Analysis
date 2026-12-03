import unittest
from unittest.mock import MagicMock, patch

from flask_app.app import app


class FlaskAppTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()

    def test_home_page(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'<title>Sentiment Analysis</title>', response.data)

    def test_predict_page(self):
        features = MagicMock()
        features.nnz = 1
        features.toarray.return_value = [[1]]
        vectorizer = MagicMock()
        vectorizer.transform.return_value = features
        model = MagicMock()
        model.predict.return_value = [1]

        with (
            patch("flask_app.app.normalize_text", return_value="happy"),
            patch("flask_app.app.load_vectorizer", return_value=vectorizer),
            patch("flask_app.app.load_registry_model", return_value=model),
        ):
            response = self.client.post(
                "/predict", data={"text": "I love this!"}
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(
            b'Happy' in response.data or b'Sad' in response.data,
            "Response should contain either 'Happy' or 'Sad'"
        )


if __name__ == '__main__':
    unittest.main()