
from __future__ import annotations
import argparse, os, json
import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import (
    roc_auc_score, average_precision_score, classification_report,
    confusion_matrix, roc_curve, precision_recall_curve
)
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
from .data import load_data, make_splits

def get_argparser():
    p = argparse.ArgumentParser(description="Evaluate trained pipeline")
    p.add_argument("--data", required=True, help="Path to CSV")
    p.add_argument("--target", default="default", help="Target column (0/1)")
    p.add_argument("--model", required=True, help="Path to joblib pipeline")
    p.add_argument("--figdir", default="reports/figures", help="Where to save plots")
    return p

def save_plot(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)

def main():
    args = get_argparser().parse_args()
    pipe = load(args.model)
    X, y = load_data(args.data, args.target)
    (_, _), (_, _), (X_test, y_test) = make_splits(X, y)

    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "report": classification_report(y_test, pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }
    print(json.dumps(metrics, indent=2))

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, proba)
    fig1 = plt.figure()
    plt.plot(fpr, tpr, label="ROC")
    plt.plot([0,1], [0,1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    save_plot(fig1, os.path.join(args.figdir, "roc_curve.png"))

    # Precision-Recall curve
    prec, rec, _ = precision_recall_curve(y_test, proba)
    fig2 = plt.figure()
    plt.plot(rec, prec, label="PR")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    save_plot(fig2, os.path.join(args.figdir, "pr_curve.png"))

    # Confusion matrix (as image)
    cm = confusion_matrix(y_test, pred)
    fig3 = plt.figure()
    im = plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    classes = ["No Default", "Default"]
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], "d"),
                     ha="center", va="center")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    save_plot(fig3, os.path.join(args.figdir, "confusion_matrix.png"))

    # Calibration curve
    prob_true, prob_pred = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")
    fig4 = plt.figure()
    plt.plot(prob_pred, prob_true, marker="o", label="Calibration")
    plt.plot([0,1], [0,1], linestyle="--")
    plt.xlabel("Predicted probability")
    plt.ylabel("True probability in bin")
    plt.title("Calibration Curve")
    plt.legend()
    save_plot(fig4, os.path.join(args.figdir, "calibration_curve.png"))

    # Dump metrics json
    os.makedirs(os.path.dirname(args.figdir), exist_ok=True)
    with open(os.path.join(os.path.dirname(args.figdir), "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
