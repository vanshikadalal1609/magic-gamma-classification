"""Train and evaluate five classifiers on the UCI MAGIC Gamma Telescope data."""
import argparse
import urllib.request
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, RocCurveDisplay)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

FEATURES = ["fLength","fWidth","fSize","fConc","fConc1","fAsym","fM3Long","fM3Trans","fAlpha","fDist"]
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/magic/magic04.data"

def load_data(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading MAGIC dataset from UCI...")
        try:
            urllib.request.urlretrieve(URL, path)
        except Exception as exc:
            raise RuntimeError(f"Download failed. Download magic04.data from https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope and save it to {path}") from exc
    df = pd.read_csv(path, header=None, names=FEATURES + ["class"])
    df["class"] = df["class"].astype(str).str.strip().str.lower()
    if not set(df["class"].unique()).issubset({"g","h"}):
        raise ValueError("Expected labels 'g' and 'h'. Check the dataset file.")
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    return df.dropna(subset=["class"])

def make_pipeline(estimator):
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()), ("model", estimator)])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/magic04.data"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if not 0.05 <= args.test_size <= 0.5:
        parser.error("--test-size must be between 0.05 and 0.5")

    df = load_data(args.data)
    X, y = df[FEATURES], (df["class"] == "g").astype(int)  # gamma is positive class
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y)
    models = {
        "KNN": make_pipeline(KNeighborsClassifier(n_neighbors=5)),
        "Gaussian Naive Bayes": make_pipeline(GaussianNB()),
        "Logistic Regression": make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.seed)),
        "SVM RBF": make_pipeline(SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=args.seed)),
        "ANN MLP": make_pipeline(MLPClassifier(hidden_layer_sizes=(64,32), early_stopping=True, max_iter=300, random_state=args.seed)),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    rows, best_name, best_model, best_f1 = [], None, None, -1
    fig_roc, ax_roc = plt.subplots(figsize=(8,6))
    for name, pipeline in models.items():
        print(f"\nTraining {name}...")
        model = clone(pipeline).fit(X_train, y_train)
        pred, prob = model.predict(X_test), model.predict_proba(X_test)[:,1]
        score = f1_score(y_test, pred, zero_division=0)
        rows.append({"model":name, "accuracy":accuracy_score(y_test,pred),
            "precision":precision_score(y_test,pred,zero_division=0),
            "recall":recall_score(y_test,pred,zero_division=0),
            "f1_score":score, "roc_auc":roc_auc_score(y_test,prob)})
        print(classification_report(y_test, pred, target_names=["Hadron (h)","Gamma (g)"], zero_division=0))
        cm = confusion_matrix(y_test,pred)
        fig, ax = plt.subplots(figsize=(5,4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Hadron","Gamma"], yticklabels=["Hadron","Gamma"])
        ax.set(xlabel="Predicted", ylabel="Actual", title=f"Confusion Matrix — {name}")
        fig.tight_layout()
        fig.savefig(args.output / f"confusion_matrix_{name.lower().replace(' ','_')}.png", dpi=150)
        plt.close(fig)
        RocCurveDisplay.from_predictions(y_test, prob, name=name, ax=ax_roc)
        if score > best_f1:
            best_name, best_model, best_f1 = name, model, score

    results = pd.DataFrame(rows).sort_values("f1_score", ascending=False)
    results.to_csv(args.output / "model_comparison.csv", index=False)
    ax_roc.plot([0,1],[0,1],"--",color="grey",label="Chance")
    ax_roc.set_title("ROC Curves — MAGIC Gamma Telescope")
    ax_roc.legend(loc="lower right")
    fig_roc.tight_layout()
    fig_roc.savefig(args.output / "roc_curves.png", dpi=150)
    plt.close(fig_roc)
    joblib.dump(best_model, args.output / "best_model.joblib")
    print("\nMODEL COMPARISON\n", results.to_string(index=False, float_format=lambda x:f"{x:.4f}"))
    print(f"\nBest by test F1: {best_name} ({best_f1:.4f})")
    print(f"Saved outputs to {args.output.resolve()}")

if __name__ == "__main__":
    main()
