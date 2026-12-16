"""Module 09: Bayes' Theorem posterior probability calculation."""


def posterior_probability(
    prior: float,
    sensitivity: float,
    false_positive_rate: float,
) -> tuple[float, float]:
    """Return total positive evidence P(Pos) and posterior P(Disease|Pos)."""
    p_no_disease = 1.0 - prior
    p_positive = (sensitivity * prior) + (false_positive_rate * p_no_disease)
    p_disease_given_pos = (sensitivity * prior) / p_positive
    return p_positive, p_disease_given_pos


def main() -> None:
    p_pos, p_posterior = posterior_probability(
        prior=0.01,
        sensitivity=0.99,
        false_positive_rate=0.05,
    )
    print(f"Total probability of testing positive: {p_pos:.4f}")
    print(f"Posterior probability of actually having disease: {p_posterior * 100:.2f}%")


if __name__ == "__main__":
    main()
