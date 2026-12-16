"""Module 10: Central Limit Theorem convergence simulation."""

import numpy as np
from scipy import stats


def simulate_clt(
    scale: float = 10.0,
    population_size: int = 100_000,
    sample_size: int = 40,
    num_samples: int = 1_000,
    seed: int = 42,
) -> dict[str, float]:
    """Draw repeated samples from an exponential population and inspect sample means."""
    rng = np.random.default_rng(seed)
    population = rng.exponential(scale=scale, size=population_size)
    sample_means = np.array(
        [np.mean(rng.choice(population, size=sample_size)) for _ in range(num_samples)]
    )
    theoretical_se = float(np.std(population) / np.sqrt(sample_size))
    return {
        "population_mean": float(np.mean(population)),
        "population_skew": float(stats.skew(population)),
        "sample_means_mean": float(np.mean(sample_means)),
        "sample_means_std": float(np.std(sample_means, ddof=1)),
        "theoretical_se": theoretical_se,
        "sample_means_skew": float(stats.skew(sample_means)),
    }


def main() -> None:
    res = simulate_clt()
    print(f"Population mean: {res['population_mean']:.4f}, skew: {res['population_skew']:.4f}")
    print(f"Sample means mean: {res['sample_means_mean']:.4f}, skew: {res['sample_means_skew']:.4f}")
    print(f"Empirical SE: {res['sample_means_std']:.4f}, Theoretical SE: {res['theoretical_se']:.4f}")


if __name__ == "__main__":
    main()
