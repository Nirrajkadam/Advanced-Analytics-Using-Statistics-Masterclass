"""Module 12: Two-sample Independent T-Test for A/B click-through rates."""

from scipy import stats


def ab_test_ctr(
    ctr_a: list[float],
    ctr_b: list[float],
    alpha: float = 0.05,
) -> tuple[float, float, bool]:
    """Run Welch/Student two-sample t-test and return (t_stat, p_value, reject_h0)."""
    t_stat, p_val = stats.ttest_ind(ctr_a, ctr_b)
    return float(t_stat), float(p_val), bool(p_val < alpha)


def main() -> None:
    ctr_a = [0.12, 0.15, 0.11, 0.14, 0.13, 0.16, 0.12, 0.14, 0.11, 0.13]
    ctr_b = [0.16, 0.18, 0.15, 0.17, 0.16, 0.19, 0.14, 0.18, 0.15, 0.17]

    t_stat, p_val, significant = ab_test_ctr(ctr_a, ctr_b)
    print(f"T-statistic: {t_stat:.4f}")
    print(f"P-value: {p_val:.6f}")
    if significant:
        print("Decision: Reject Null Hypothesis (H0). The difference is statistically significant.")
    else:
        print("Decision: Fail to reject Null Hypothesis (H0). The difference is due to random chance.")


if __name__ == "__main__":
    main()
