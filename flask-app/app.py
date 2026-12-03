import pickle
from pathlib import Path

from flask import Flask, render_template, request
import dagshub
import mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FLASK_APP_DIR = Path(__file__).resolve().parent
VECTORIZER_PATH = PROJECT_ROOT / "models" / "vectorizer.pkl"
MODEL_NAME = "my_model"

from preprocessing_utility import normalize_text

dagshub.init(
    repo_owner="Divyanshu-Kumar19",
    repo_name="mlops-mini-project",
    mlflow=True,
)


def load_registry_model():
    client = mlflow.tracking.MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    ready_versions = [
        version for version in versions if version.status == "READY"
    ]
    if not ready_versions:
        raise RuntimeError(
            f"No ready versions found for registered model {MODEL_NAME!r}. "
            "Run the DVC model-registration stage first."
        )

    model_version = max(ready_versions, key=lambda version: int(version.version))
    model_uri = f"models:/{MODEL_NAME}/{model_version.version}"
    return mlflow.pyfunc.load_model(model_uri)


model = load_registry_model()

with VECTORIZER_PATH.open("rb") as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)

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

    features = vectorizer.transform([normalized_text])
    if features.nnz == 0:
        return render_template(
            "index.html",
            result=None,
            text=text,
            error="The text has no words known to the model.",
        ), 400

    prediction = int(model.predict(features.toarray())[0])
    result = "Happy" if prediction == 1 else "Sad"
    return render_template(
        "index.html", result=result, text=text, error=None
    )


if __name__ == "__main__":
    app.run()
