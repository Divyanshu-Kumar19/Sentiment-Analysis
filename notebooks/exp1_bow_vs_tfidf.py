import re
import string
import tempfile
import joblib

import dagshub
import mlflow
import mlflow.sklearn
import nltk
import pandas as pd

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from xgboost import XGBClassifier


# ------------------------------------------------------------------
# NLTK Downloads
# ------------------------------------------------------------------

nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")


# ------------------------------------------------------------------
# DagsHub + MLflow
# ------------------------------------------------------------------

dagshub.init(
    repo_owner="Divyanshu-Kumar19",
    repo_name="mlops-mini-project",
    mlflow=True,
)

mlflow.set_experiment("Bow vs Tfidf v3")


# ------------------------------------------------------------------
# Load Dataset
# ------------------------------------------------------------------

df = pd.read_csv(
    "https://raw.githubusercontent.com/campusx-official/jupyter-masterclass/main/tweet_emotions.csv"
).drop(columns=["tweet_id"])


# ------------------------------------------------------------------
# Text Preprocessing Functions
# ------------------------------------------------------------------

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))


def lower_case(text):
    return str(text).lower()


def remove_stop_words(text):
    return " ".join(
        word
        for word in text.split()
        if word not in stop_words
    )


def removing_numbers(text):
    return "".join(
        char
        for char in text
        if not char.isdigit()
    )


def removing_punctuations(text):
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(
        r"[%s]" % re.escape(string.punctuation),
        "",
        text,
    )
    return re.sub(r"\s+", " ", text).strip()


def removing_urls(text):
    return re.sub(
        r"https?://\S+|www\.\S+",
        "",
        text,
    )


def lemmatization(text):
    return " ".join(
        lemmatizer.lemmatize(word)
        for word in text.split()
    )


def normalize_text(df):
    df["content"] = df["content"].apply(lower_case)
    df["content"] = df["content"].apply(removing_urls)
    df["content"] = df["content"].apply(remove_stop_words)
    df["content"] = df["content"].apply(removing_numbers)
    df["content"] = df["content"].apply(removing_punctuations)
    df["content"] = df["content"].apply(lemmatization)

    return df


# ------------------------------------------------------------------
# Preprocessing
# ------------------------------------------------------------------

df = normalize_text(df)

df = df[
    df["sentiment"].isin(
        ["happiness", "sadness"]
    )
].copy()

df["sentiment"] = df["sentiment"].map(
    {
        "sadness": 0,
        "happiness": 1,
    }
)


# ------------------------------------------------------------------
# Vectorizers
# ------------------------------------------------------------------

vectorizers = {
    "BoW": CountVectorizer(),
    "TF-IDF": TfidfVectorizer(),
}


# ------------------------------------------------------------------
# Models
# ------------------------------------------------------------------

algorithms = {
    "LogisticRegression": LogisticRegression(
        random_state=42,
        max_iter=1000,
    ),
    "MultinomialNB": MultinomialNB(),
    "RandomForest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
    ),
    "GradientBoosting": GradientBoostingClassifier(
        n_estimators=100,
        random_state=42,
    ),
    "XGBoost": XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=100,
        random_state=42,
    ),
}


# ------------------------------------------------------------------
# End Existing Run
# ------------------------------------------------------------------

if mlflow.active_run():
    mlflow.end_run()


# ------------------------------------------------------------------
# Parent Run
# ------------------------------------------------------------------

with mlflow.start_run(run_name="All Experiments"):

    for algo_name, algorithm in algorithms.items():

        for vec_name, vectorizer in vectorizers.items():

            print(f"\nRunning: {algo_name} + {vec_name}")

            try:

                with mlflow.start_run(
                    run_name=f"{algo_name} with {vec_name}",
                    nested=True,
                ):

                    # ------------------------------------
                    # Feature Extraction
                    # ------------------------------------

                    X = vectorizer.fit_transform(
                        df["content"]
                    )

                    y = df["sentiment"]

                    X_train, X_test, y_train, y_test = (
                        train_test_split(
                            X,
                            y,
                            test_size=0.2,
                            random_state=42,
                            stratify=y,
                        )
                    )

                    # ------------------------------------
                    # Gradient Boosting needs dense input
                    # ------------------------------------

                    if algo_name == "GradientBoosting":

                        X_train_model = X_train.toarray()
                        X_test_model = X_test.toarray()

                    else:

                        X_train_model = X_train
                        X_test_model = X_test

                    # ------------------------------------
                    # Parameters
                    # ------------------------------------

                    mlflow.log_params(
                        {
                            "algorithm": algo_name,
                            "vectorizer": vec_name,
                            "test_size": 0.2,
                        }
                    )

                    # ------------------------------------
                    # Train
                    # ------------------------------------

                    model = algorithm

                    model.fit(
                        X_train_model,
                        y_train,
                    )

                    # ------------------------------------
                    # Hyperparameters
                    # ------------------------------------

                    if hasattr(model, "n_estimators"):
                        mlflow.log_param(
                            "n_estimators",
                            model.n_estimators,
                        )

                    if hasattr(model, "learning_rate"):
                        mlflow.log_param(
                            "learning_rate",
                            model.learning_rate,
                        )

                    if hasattr(model, "C"):
                        mlflow.log_param(
                            "C",
                            model.C,
                        )

                    if hasattr(model, "alpha"):
                        mlflow.log_param(
                            "alpha",
                            model.alpha,
                        )

                    # ------------------------------------
                    # Prediction
                    # ------------------------------------

                    y_pred = model.predict(
                        X_test_model
                    )

                    # ------------------------------------
                    # Metrics
                    # ------------------------------------

                    accuracy = accuracy_score(
                        y_test,
                        y_pred,
                    )

                    precision = precision_score(
                        y_test,
                        y_pred,
                    )

                    recall = recall_score(
                        y_test,
                        y_pred,
                    )

                    f1 = f1_score(
                        y_test,
                        y_pred,
                    )

                    mlflow.log_metrics(
                        {
                            "accuracy": accuracy,
                            "precision": precision,
                            "recall": recall,
                            "f1_score": f1,
                        }
                    )

                    # ------------------------------------
                    # Save Vectorizer
                    # ------------------------------------

                    with tempfile.TemporaryDirectory() as tmp:

                        vectorizer_path = (
                            f"{tmp}/vectorizer.pkl"
                        )

                        joblib.dump(
                            vectorizer,
                            vectorizer_path,
                        )

                        mlflow.log_artifact(
                            vectorizer_path,
                            artifact_path="vectorizer",
                        )

                    # ------------------------------------
                    # Save Model
                    # ------------------------------------

                    try:

                        mlflow.sklearn.log_model(
                            sk_model=model,
                            name="model",
                            serialization_format="pickle",
                        )

                    except Exception as e:

                        print(
                            f"Model logging failed: {e}"
                        )

                    # ------------------------------------
                    # Source File
                    # ------------------------------------

                    try:
                        mlflow.log_artifact(__file__)
                    except Exception:
                        pass

                    # ------------------------------------
                    # Results
                    # ------------------------------------

                    print(
                        f"Accuracy  : {accuracy:.4f}"
                    )
                    print(
                        f"Precision : {precision:.4f}"
                    )
                    print(
                        f"Recall    : {recall:.4f}"
                    )
                    print(
                        f"F1 Score  : {f1:.4f}"
                    )

            except Exception as e:

                print(
                    f"\nFAILED -> {algo_name} + {vec_name}"
                )
                print(e)

                continue


print("\n✅ All experiments completed.")