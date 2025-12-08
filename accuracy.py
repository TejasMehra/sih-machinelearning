# accuracy.py
"""
Evaluate the flood classifier on BOTH train and test datasets.

This version is robust to CSV rows where the text column contains
unescaped commas (it falls back to manual parsing using rsplit on the
last comma which separates the label).

Expected files:
 - flood_classifier.pkl        (joblib dump containing (vectorizer, clf))
 - flood_dataset.csv           (training data)
 - test_dataset.csv            (test data)  <-- may contain commas in text

Outputs:
 - train_results.csv           (per-sample predictions)
 - test_results.csv            (per-sample predictions)
 - confusion_matrix_train.png
 - confusion_matrix_test.png
 - bad_rows.csv                (if fallback parsing had to skip/mend rows)
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    auc,
)
from pandas.errors import ParserError

# File paths
TRAIN_CSV = "flood_dataset.csv"
TEST_CSV = "test_dataset.csv"
MODEL_PKL = "flood_classifier.pkl"


def load_model():
    if not os.path.exists(MODEL_PKL):
        raise FileNotFoundError("ERROR: flood_classifier.pkl not found.")
    loaded = joblib.load(MODEL_PKL)
    # Expect (vectorizer, clf)
    if isinstance(loaded, (list, tuple)) and len(loaded) == 2:
        return loaded[0], loaded[1]
    else:
        raise ValueError("Expected joblib dump with (vectorizer, clf).")


def load_dataset(path):
    """
    Robust loader: first try pd.read_csv normally. On ParserError,
    fall back to manual parsing using rsplit(',', 1) per line.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")

    try:
        # normal read (handles well-formed CSVs with quoted fields)
        df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
        # ensure columns
        if "text" in df.columns and "label" in df.columns:
            df = df[["text", "label"]].dropna(subset=["text"]).reset_index(drop=True)
            df["label"] = df["label"].astype(int)
            return df
        # maybe file has no header, try to coerce
        if df.shape[1] == 2:
            df.columns = ["text", "label"]
            df = df.dropna(subset=["text"]).reset_index(drop=True)
            df["label"] = df["label"].astype(int)
            return df
        # else fall through to manual parser
        raise ParserError("CSV read did not produce expected 2 columns")
    except (ParserError, pd.errors.EmptyDataError) as e:
        print(f"[WARN] pandas failed to parse '{path}' normally: {e}")
        print("[INFO] Falling back to manual line parsing (rsplit on last comma).")

        texts = []
        labels = []
        bad_lines = []
        with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
            lines = fh.read().splitlines()

        if not lines:
            raise ValueError("CSV file is empty")

        # detect and skip header if it looks like one
        header = lines[0].strip()
        start_idx = 1 if ("text" in header.lower() and "label" in header.lower()) else 0

        for i, raw in enumerate(lines[start_idx:], start=start_idx + 1):
            if raw.strip() == "":
                continue
            # split by last comma
            if "," not in raw:
                bad_lines.append((i, raw))
                continue
            try:
                text_part, label_part = raw.rsplit(",", 1)
                label = label_part.strip()
                # allow labels like "0" or "1" possibly with quotes/spaces
                label = label.strip().strip('"').strip("'")
                if label not in {"0", "1"}:
                    # maybe row has extra commas and label not last token -> attempt more robust approach
                    # as a last attempt, try to find last token that is 0 or 1
                    parts = [p.strip() for p in raw.split(",")]
                    found = None
                    for j in range(len(parts)-1, -1, -1):
                        if parts[j] in {"0", "1"}:
                            found = j
                            break
                    if found is None:
                        bad_lines.append((i, raw))
                        continue
                    label = parts[found]
                    text_part = ",".join(parts[:found])
                texts.append(text_part.strip().strip('"').strip("'"))
                labels.append(int(label))
            except Exception:
                bad_lines.append((i, raw))
                continue

        if not texts:
            raise ValueError("No valid rows parsed from the CSV file.")

        df = pd.DataFrame({"text": texts, "label": labels})
        if bad_lines:
            # save bad lines for inspection
            bad_df = pd.DataFrame(bad_lines, columns=["line_no", "raw"])
            try:
                bad_df.to_csv("bad_rows.csv", index=False, encoding="utf-8-sig")
                print(f"[WARN] Saved {len(bad_lines)} bad/malformed rows to bad_rows.csv")
            except Exception:
                print("[WARN] Could not write bad_rows.csv")

        return df.reset_index(drop=True)


def evaluate(df, vectorizer, clf, name="dataset"):
    texts = df["text"].astype(str).tolist()
    y_true = df["label"].astype(int).to_numpy()

    # Vectorize
    X = vectorizer.transform(texts)

    # Predict
    y_pred = clf.predict(X)
    y_pred = np.array(list(map(int, y_pred)))

    # Predict probabilities
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X)[:, 1]
    else:
        # fallback: decision function → probability via sigmoid
        try:
            scores = clf.decision_function(X)
            proba = 1 / (1 + np.exp(-scores))
        except Exception:
            proba = np.zeros(len(y_true))

    # Metrics
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, digits=4)
    cm = confusion_matrix(y_true, y_pred)

    # ROC AUC and PR AUC
    roc_auc = None
    pr_auc = None
    if len(np.unique(y_true)) == 2:
        try:
            roc_auc = roc_auc_score(y_true, proba)
            precision, recall, _ = precision_recall_curve(y_true, proba)
            pr_auc = auc(recall, precision)
        except Exception:
            pass

    # Output predictions
    out = df.copy()
    out["pred_label"] = y_pred
    out["pred_proba"] = proba
    out.to_csv(f"{name}_results.csv", index=False, encoding="utf-8-sig")

    # Confusion Matrix Plot
    try:
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"Confusion Matrix - {name}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12)

        plt.tight_layout()
        plt.savefig(f"confusion_matrix_{name}.png")
        plt.close()
    except Exception as e:
        print(f"[WARN] Failed to save confusion matrix for {name}: {e}")

    return acc, report, roc_auc, pr_auc


def main():
    print("Loading model...")
    vectorizer, clf = load_model()

    print("\nLoading TRAIN dataset...")
    train_df = load_dataset(TRAIN_CSV)

    print("\nLoading TEST dataset...")
    test_df = load_dataset(TEST_CSV)

    print("\n=== Evaluating TRAIN set ===")
    train_acc, train_report, train_roc, train_pr = evaluate(
        train_df, vectorizer, clf, name="train"
    )
    print(train_report)
    print(f"Train Accuracy: {train_acc:.4f}")
    if train_roc is not None:
        print(f"Train ROC AUC: {train_roc:.4f}")
        print(f"Train PR AUC:  {train_pr:.4f}")

    print("\n=== Evaluating TEST set ===")
    test_acc, test_report, test_roc, test_pr = evaluate(
        test_df, vectorizer, clf, name="test"
    )
    print(test_report)
    print(f"Test Accuracy: {test_acc:.4f}")
    if test_roc is not None:
        print(f"Test ROC AUC: {test_roc:.4f}")
        print(f"Test PR AUC:  {test_pr:.4f}")

    print("\n[OK] Evaluation complete.")
    print("Results saved as train_results.csv, test_results.csv, and confusion matrix images.")


if __name__ == "__main__":
    main()
