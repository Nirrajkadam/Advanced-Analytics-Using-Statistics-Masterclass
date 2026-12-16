"""Module 03: Summary Statistics (Mean, Median, Mode, Variance, Standard Deviation)."""

import numpy as np
from scipy import stats


def summarize(values: list[float]) -> dict[str, float]:
    """Compute central tendency and Bessel-corrected dispersion metrics."""
    arr = np.asarray(values, dtype=float)
    mode_val = float(stats.mode(arr, keepdims=True).mode[0])
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "mode": mode_val,
        "sample_variance": float(np.var(arr, ddof=1)),
        "sample_std": float(np.std(arr, ddof=1)),
    }


def main() -> None:
    data = [10, 12, 15, 18, 20, 22, 22, 25, 30, 45]
    metrics = summarize(data)
    print(f"Mean: {metrics['mean']}")
    print(f"Median: {metrics['median']}")
    print(f"Mode: {metrics['mode']}")
    print(f"Sample Variance: {metrics['sample_variance']:.4f}")
    print(f"Sample Standard Deviation: {metrics['sample_std']:.4f}")


if __name__ == "__main__":
    main()
