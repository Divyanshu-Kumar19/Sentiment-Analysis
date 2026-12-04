import pickle
from functools import lru_cache
from pathlib import Path

from flask import Flask, render_template, request
import mlflow

from src.mlflow_tracking import configure_mlflow
from .preprocessing_utility import normalize_text


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FLASK_APP_DIR = Path(__file__).resolve().parent
VECTORIZER_PATH = PROJECT_ROOT / "models" / "vectorizer.pkl"
MODEL_NAME = "my_model"


@lru_cache(maxsize=1)
def load_registry_model():
    configure_mlflow()
    return mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")


@lru_cache(maxsize=1)
def load_vectorizer():
    with VECTORIZER_PATH.open("rb") as vectorizer_file:
        return pickle.load(vectorizer_file)


app = Flask(__name__, template_folder=str(FLASK_APP_DIR / "templates"))

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", result=None, text="", error=None)


@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("text", "").strip()
    if not text:
        return (
            render_template(
                "index.html",
                result=None,
                text=text,
                error="Enter some text to analyze.",
            ),
            400,
        )

    normalized_text = normalize_text(text)
    if not normalized_text:
        return render_template(
            "index.html",
            result=None,
            text=text,
            error="Enter text containing words the model can analyze.",
        ), 400

    features = load_vectorizer().transform([normalized_text])
    if features.nnz == 0:
        return render_template(
            "index.html",
            result=None,
            text=text,
            error="The text has no words known to the model.",
        ), 400

    prediction = int(load_registry_model().predict(features.toarray())[0])
    result = "Happy" if prediction == 1 else "Sad"
    return render_template(
        "index.html", result=result, text=text, error=None
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0")
