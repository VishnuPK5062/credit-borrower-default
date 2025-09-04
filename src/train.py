
from __future__ import annotations
import argparse, json, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline as SKPipeline
from joblib import dump
from .data import load_data, make_splits, describe_splits
from .features import build_preprocessor
from .utils import RANDOM_STATE

# Optional SMOTE (from imbalanced-learn)
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    IMBLEARN_AVAILABLE = True
except Exception:
    IMBLEARN_AVAILABLE = False

def get_argparser():
    p = argparse.ArgumentParser(description="Train Logistic Regression for default prediction")
    p.add_argument("--data", required=True, help="Path to CSV")
    p.add_argument("--target", default="default", help="Target column (0/1)")
    p.add_argument("--outdir", default="models", help="Output directory")
    p.add_argument("--use-smote", action="store_true", help="Apply SMOTE on training folds")
    return p

def main():
    args = get_argparser().parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    X, y = load_data(args.data, args.target)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = make_splits(X, y)

    preprocessor = build_preprocessor(X_train)

    # Base classifier
    base_lr = LogisticRegression(
        class_weight="balanced",
        solver="liblinear",  # supports l1/l2
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

    # Pipeline (optionally with SMOTE)
    if args.use_smote:
        if not IMBLEARN_AVAILABLE:
            raise SystemExit("imblearn not installed. Remove --use-smote or install imbalanced-learn.")
        pipe_cls = ImbPipeline
        steps = [("prep", preprocessor), ("smote", SMOTE(random_state=RANDOM_STATE)), ("clf", base_lr)]
    else:
        pipe_cls = SKPipeline
        steps = [("prep", preprocessor), ("clf", base_lr)]

    pipeline = pipe_cls(steps=steps)

    # Hyperparameter search
    grid = {
        "clf__penalty": ["l1", "l2"],
        "clf__C": np.logspace(-3, 2, 10),  # 0.001 ... 100
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=1,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    best_params = search.best_params_
    cv_score = float(search.best_score_)

    # Fit on train+val for final model
    X_trainval = X_train.append(X_val, ignore_index=True)
    y_trainval = y_train.append(y_val, ignore_index=True)
    best_model.fit(X_trainval, y_trainval)

    # Save
    pipe_path = os.path.join(args.outdir, "best_pipeline.joblib")
    dump(best_model, pipe_path)

    meta = {
        "best_params": best_params,
        "cv_roc_auc_mean": cv_score,
        "splits": describe_splits(y_train, y_val, y_test),
        "random_state": RANDOM_STATE,
        "use_smote": bool(args.use_smote),
        "artifact": os.path.abspath(pipe_path),
    }
    with open(os.path.join(args.outdir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("Saved:", pipe_path)
    print("Metadata:", json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
