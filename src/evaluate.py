# src/evaluate.py
# Evaluation utilities: paired bootstrap confidence intervals, confusion matrix, and inference latency.


def paired_bootstrap_ci(y_true, preds_a, preds_b, n_resamples=1000, alpha=0.05, seed=42):
    # Compute paired bootstrap confidence intervals comparing two models on the same test set.
    raise NotImplementedError


def compute_confusion_matrix(y_true, y_pred, class_names=None):
    # Compute and optionally format the confusion matrix across plant disease classes.
    raise NotImplementedError


def measure_inference_latency(model, input_tensor, num_runs=100, warmup_runs=10):
    # Measure average and percentile single-image inference latency in milliseconds.
    raise NotImplementedError
