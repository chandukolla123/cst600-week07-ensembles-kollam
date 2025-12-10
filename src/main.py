import argparse
import os

from data_load import load_data, split_data
from preprocess import make_preprocess_pipeline
from base_tree import build_base_tree
from bagging import build_bagging
from boosting import build_boosting
from evaluate import evaluate, save_conf_matrix, run_cv

def main(random_state=42, outdir="figures"):
    os.makedirs(outdir, exist_ok=True)

    # Load and split data
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y, random_state=random_state)

    # Preprocess
    preprocess = make_preprocess_pipeline(scale=False)
    X_train_p = preprocess.fit_transform(X_train)
    X_test_p = preprocess.transform(X_test)

    # Models
    models = {
        "decision_tree": build_base_tree(random_state),
        "bagging": build_bagging(random_state),
        "boosting": build_boosting(random_state)
    }

    # Train + evaluate
    for name, model in models.items():
        print("\n=====================================")
        print(f"MODEL: {name.upper()}")
        print("=====================================")

        model.fit(X_train_p, y_train)
        metrics = evaluate(model, X_test_p, y_test)

        # Display metrics
        for k, v in metrics.items():
            if k != "confusion_matrix":
                print(f"{k}: {v:.4f}")

        # Save confusion matrix
        save_conf_matrix(metrics["confusion_matrix"], name, outdir)

        # CV stability check
        mean_cv, std_cv = run_cv(model, X_train_p, y_train)
        print(f"CV F1 Mean: {mean_cv:.4f}, Std: {std_cv:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--outdir", type=str, default="figures")
    args = parser.parse_args()
    main(args.random_state, args.outdir)
