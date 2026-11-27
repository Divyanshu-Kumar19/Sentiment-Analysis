import re
import string

import dagshub
import mlflow
import mlflow.sklearn
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split


DATA_URL = (
    "https://raw.githubusercontent.com/campusx-official/"
    "jupyter-masterclass/main/tweet_emotions.csv"
)
lemmatizer = WordNetLemmatizer()
stop_words = set()


def lower_case(text):
    """Convert text to lowercase."""
    return str(text).lower()


def remove_stop_words(text):
    """Remove English stop words from text."""
    return " ".join(
        word for word in str(text).split() if word not in stop_words
    )


def removing_numbers(text):
    """Remove digits from text."""
    return "".join(char for char in str(text) if not char.isdigit())


def removing_punctuations(text):
    """Remove bracketed content and punctuation from text."""
    text = re.sub(r"\[.*?\]", "", str(text))
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)
    return re.sub(r"\s+", " ", text).strip()


def removing_urls(text):
    """Remove URLs from text."""
    return re.sub(r"https?://\S+|www\.\S+", "", str(text))


def lemmatization(text):
    """Lemmatize each word in text."""
    return " ".join(lemmatizer.lemmatize(word) for word in str(text).split())


def normalize_text(dataframe):
    """Apply the experiment's text-cleaning steps to the content column."""
    dataframe = dataframe.copy()
    dataframe["content"] = dataframe["content"].apply(lower_case)
    dataframe["content"] = dataframe["content"].apply(removing_urls)
    dataframe["content"] = dataframe["content"].apply(remove_stop_words)
    dataframe["content"] = dataframe["content"].apply(removing_numbers)
    dataframe["content"] = dataframe["content"].apply(removing_punctuations)
    dataframe["content"] = dataframe["content"].apply(lemmatization)
    return dataframe


def main():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

    stop_words.update(stopwords.words("english"))

    dagshub.init(
        repo_owner="Divyanshu-Kumar19",
        repo_name="mlops-mini-project",
        mlflow=True,
    )
    mlflow.set_experiment("LOR Hyperparameter Tuning")

    dataframe = pd.read_csv(DATA_URL)
    required_columns = {"sentiment", "content"}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_columns)}"
        )

    dataframe = dataframe.drop(columns=["tweet_id"], errors="ignore")
    dataframe["content"] = dataframe["content"].fillna("").astype(str)
    dataframe = normalize_text(dataframe)
    dataframe = dataframe[
        dataframe["sentiment"].isin(["happiness", "sadness"])
    ].copy()
    if dataframe.empty:
        raise ValueError("No happiness or sadness examples found in the dataset.")

    dataframe["sentiment"] = dataframe["sentiment"].map(
        {"sadness": 0, "happiness": 1}
    )

    vectorizer = CountVectorizer()
    features = vectorizer.fit_transform(dataframe["content"])
    labels = dataframe["sentiment"]
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    parameter_grid = {
        "C": [0.1, 1, 10],
        "penalty": ["l1", "l2"],
        "solver": ["liblinear"],
    }

    with mlflow.start_run(run_name="Logistic Regression Hyperparameter Tuning"):
        grid_search = GridSearchCV(
            LogisticRegression(max_iter=1000, random_state=42),
            parameter_grid,
            cv=5,
            scoring="f1",
            n_jobs=-1,
        )
        grid_search.fit(X_train, y_train)

        cv_results = grid_search.cv_results_
        for params, mean_score, std_score in zip(
            cv_results["params"],
            cv_results["mean_test_score"],
            cv_results["std_test_score"],
        ):
            model = LogisticRegression(
                **params,
                max_iter=1000,
                random_state=42,
            )
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            accuracy = accuracy_score(y_test, predictions)
            precision = precision_score(y_test, predictions, zero_division=0)
            recall = recall_score(y_test, predictions, zero_division=0)
            f1 = f1_score(y_test, predictions, zero_division=0)

            with mlflow.start_run(
                run_name=(
                    f"Logistic Regression C={params['C']} "
                    f"penalty={params['penalty']}"
                ),
                nested=True,
            ):
                mlflow.log_params(params)
                mlflow.log_metrics(
                    {
                        "mean_cv_score": float(mean_score),
                        "std_cv_score": float(std_score),
                        "accuracy": accuracy,
                        "precision": precision,
                        "recall": recall,
                        "f1_score": f1,
                    }
                )
                mlflow.sklearn.log_model(sk_model=model, name="model")

            print(
                f"Params: {params} | Mean CV F1: {mean_score:.4f} "
                f"| Std CV F1: {std_score:.4f}"
            )
            print(
                f"Accuracy: {accuracy:.4f} | Precision: {precision:.4f} "
                f"| Recall: {recall:.4f} | F1: {f1:.4f}"
            )

        best_params = grid_search.best_params_
        best_score = grid_search.best_score_
        mlflow.log_params(best_params)
        mlflow.log_metric("best_f1_score", float(best_score))

        print(f"\nBest Params: {best_params}")
        print(f"Best CV F1 Score: {best_score:.4f}")


if __name__ == "__main__":
    main()