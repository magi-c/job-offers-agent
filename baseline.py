"""Compare the TensorFlow preference model with simple baselines on your ratings.

Usage:
    python baseline.py

Every model is evaluated with stratified cross-validation: each offer is scored
by a model that did not see it during training, so the numbers are comparable.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

import db
from models import JobOffer

MIN_EXAMPLES = 10


def tensorflow_scores(texts: list[str], y: np.ndarray, cv) -> np.ndarray:
    """Out-of-fold predictions of the same model that train.py uses."""
    import ml  # TensorFlow loads slowly, so import only here

    probs = np.zeros(len(y))
    for train_idx, test_idx in cv.split(texts, y):
        train_texts = [texts[i] for i in train_idx]
        test_texts = [texts[i] for i in test_idx]
        model = ml.build_model(train_texts)
        model.fit(ml.to_tensor(train_texts), y[train_idx].astype("float32"), epochs=30, verbose=0)
        probs[test_idx] = model.predict(ml.to_tensor(test_texts), verbose=0)[:, 0]
    return probs


def print_result(name: str, y: np.ndarray, probs: np.ndarray) -> None:
    accuracy = accuracy_score(y, probs >= 0.5)
    auc = roc_auc_score(y, probs)
    print(f"{name:<32} accuracy {accuracy:.2f}   ROC AUC {auc:.2f}")


def main() -> None:
    conn = db.connect()
    rows = db.labeled(conn)
    y = np.array([r["label"] for r in rows], dtype=int)
    smaller_class = np.bincount(y, minlength=2).min()
    if len(rows) < MIN_EXAMPLES or smaller_class < 2:
        print(f"Not enough ratings: {len(rows)}. Need at least {MIN_EXAMPLES}, with 2 or more 'y' and 'n' each.")
        return

    import ml  # offer_to_text: the same input text the TensorFlow model gets
    texts = [ml.offer_to_text(JobOffer.model_validate_json(r["offer_json"])) for r in rows]
    llm_scores = np.array([r["llm_score"] for r in rows]) / 100

    cv = StratifiedKFold(n_splits=min(5, smaller_class), shuffle=True, random_state=42)
    print(f"{len(rows)} rated offers ({y.sum()} y, {len(y) - y.sum()} n), {cv.n_splits}-fold cross-validation\n")

    # 1. Always predicts the more common answer - the floor every model must beat
    majority = np.full(len(y), y.mean())
    print_result("Majority class", y, majority)

    # 2. The LLM match score alone (no training) - does it already predict your choices?
    print_result("LLM score (score / 100)", y, llm_scores)

    # 3. Classic text classifier: TF-IDF + logistic regression
    tfidf_logreg = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
    logreg = cross_val_predict(tfidf_logreg, texts, y, cv=cv, method="predict_proba")[:, 1]
    print_result("TF-IDF + logistic regression", y, logreg)

    # 4. Your TensorFlow model, trained and tested the same way
    print_result("TensorFlow model", y, tensorflow_scores(texts, y, cv))

    print("\nROC AUC: 0.5 = random, 1.0 = perfect ranking. With few ratings, differences of ~0.1 are noise.")


if __name__ == "__main__":
    main()
