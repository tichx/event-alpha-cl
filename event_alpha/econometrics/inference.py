"""Cluster-robust econometric inference and multiple-testing corrections.

Zero-dependency Python 3.10+ standard-library implementation of:
1. Cameron-Gelbach-Miller (2011) two-way clustered standard errors across event
   date and sector clusters, with finite-sample positive-semi-definite flooring.
2. Exact Student-t and Gaussian survival / cumulative distribution functions via
   Lentz's continued-fraction regularized incomplete beta evaluation.
3. Step-down Holm-Bonferroni (FWER) and step-up Benjamini-Hochberg (FDR)
   multiple hypothesis testing p-value adjustments.
"""

from __future__ import annotations

import collections
import math
import statistics
from typing import Any, Hashable, Mapping, Sequence


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for incomplete beta I_x(a, b) via Lentz's method."""
    max_iter = 200
    eps = 3.0e-15
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Compute regularized incomplete beta function I_x(a, b) for x in [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def normal_cdf(z: float) -> float:
    """Standard Gaussian cumulative distribution function Phi(z)."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def student_t_two_sided_pvalue(t_stat: float, df: float) -> float:
    """Exact two-sided p-value P(|T_df| >= |t_stat|) for Student-t distribution."""
    if not math.isfinite(t_stat):
        return 0.0
    if df <= 0.0 or not math.isfinite(df):
        return math.erfc(abs(t_stat) / math.sqrt(2.0))
    if t_stat == 0.0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    p = regularized_incomplete_beta(x, 0.5 * df, 0.5)
    return min(1.0, max(0.0, p))


def student_t_cdf(t_stat: float, df: float) -> float:
    """Exact cumulative distribution function P(T_df <= t_stat)."""
    if t_stat == 0.0:
        return 0.5
    p_two = student_t_two_sided_pvalue(t_stat, df)
    if t_stat > 0.0:
        return 1.0 - 0.5 * p_two
    return 0.5 * p_two


def _one_way_cluster_variance(
    residuals: Sequence[float],
    clusters: Sequence[Hashable],
    fallback_var: float,
) -> tuple[float, int]:
    """Compute finite-sample adjusted one-way cluster variance of the sample mean."""
    n = len(residuals)
    sums: dict[Hashable, float] = collections.defaultdict(float)
    for r, c in zip(residuals, clusters):
        sums[c] += r
    g = len(sums)
    if g <= 1:
        return fallback_var, g
    adj = g / (g - 1.0)
    meat = sum(s * s for s in sums.values())
    return adj * meat / (n * n), g


def two_way_clustered_se(
    values: Sequence[float],
    date_clusters: Sequence[Hashable],
    sector_clusters: Sequence[Hashable],
    *,
    use_t_dist: bool = True,
) -> dict[str, Any]:
    """Cameron-Gelbach-Miller (2011) two-way clustered standard error of the mean.

    Estimator:
        Var_twoway = max(
            Var_cluster(date) + Var_cluster(sector) - Var_white_hc1,
            0.5 * max(Var_cluster(date), Var_cluster(sector))
        )

    Args:
        values: Observed event returns or strategy PnL values (length N >= 2).
        date_clusters: Date / time-period cluster identifier per observation.
        sector_clusters: Sector / issuer-group cluster identifier per observation.
        use_t_dist: If True, evaluate p-values under Student-t with effective
            degrees of freedom ``max(1.0, N_eff - 1.0)``; otherwise Gaussian.

    Returns:
        Dictionary with ``mean``, ``se``, ``t_stat``, ``p_value_two_sided``,
        ``p_value_one_sided`` (for H1: mean > 0), ``n_eff``, and cluster diagnostics.
    """
    n = len(values)
    if n < 2:
        raise ValueError("two_way_clustered_se requires at least 2 observations")
    if len(date_clusters) != n or len(sector_clusters) != n:
        raise ValueError("values, date_clusters, and sector_clusters must have equal length")

    clean_vals = [float(v) for v in values]
    if not all(math.isfinite(v) for v in clean_vals):
        raise ValueError("all values must be finite numbers")

    mean_val = statistics.fmean(clean_vals)
    residuals = [v - mean_val for v in clean_vals]
    rss = sum(e * e for e in residuals)
    sample_var = rss / (n - 1)
    var_white_hc1 = rss / (n * (n - 1))

    var_date, g_date = _one_way_cluster_variance(residuals, date_clusters, var_white_hc1)
    var_sector, g_sector = _one_way_cluster_variance(residuals, sector_clusters, var_white_hc1)
    intersection_labels = list(zip(date_clusters, sector_clusters))
    var_intersection, g_intersection = _one_way_cluster_variance(
        residuals, intersection_labels, var_white_hc1
    )

    raw_var_twoway = var_date + var_sector - var_white_hc1
    psd_floor = 0.5 * max(var_date, var_sector)
    var_twoway = max(raw_var_twoway, psd_floor)
    psd_floored = raw_var_twoway < psd_floor

    se = math.sqrt(max(0.0, var_twoway))
    if sample_var <= 0.0 or var_twoway <= 0.0:
        n_eff = float(n)
    else:
        n_eff = min(float(n), max(1.0, sample_var / var_twoway))
    df_eff = max(1.0, n_eff - 1.0)

    if se == 0.0:
        if mean_val == 0.0:
            t_stat = 0.0
            p_two = 1.0
            p_one = 0.5
        else:
            t_stat = math.copysign(math.inf, mean_val)
            p_two = 0.0
            p_one = 0.0 if mean_val > 0.0 else 1.0
    else:
        t_stat = mean_val / se
        if use_t_dist:
            p_two = student_t_two_sided_pvalue(t_stat, df_eff)
            p_one = 1.0 - student_t_cdf(t_stat, df_eff)
        else:
            p_two = math.erfc(abs(t_stat) / math.sqrt(2.0))
            p_one = 1.0 - normal_cdf(t_stat)

    return {
        "n": n,
        "mean": mean_val,
        "se": se,
        "t_stat": t_stat,
        "p_value_two_sided": min(1.0, max(0.0, p_two)),
        "p_value_one_sided": min(1.0, max(0.0, p_one)),
        "n_eff": n_eff,
        "df_eff": df_eff,
        "n_date_clusters": g_date,
        "n_sector_clusters": g_sector,
        "n_intersection_clusters": g_intersection,
        "var_twoway": var_twoway,
        "var_twoway_unfloored": raw_var_twoway,
        "var_date": var_date,
        "var_sector": var_sector,
        "var_white_hc1": var_white_hc1,
        "var_intersection": var_intersection,
        "psd_floored": psd_floored,
    }


def two_way_clustered_from_records(
    records: Sequence[Mapping[str, Any]],
    value_key: str = "factor_neutral_alpha",
    date_key: str = "date",
    sector_key: str = "group",
    *,
    use_t_dist: bool = True,
) -> dict[str, Any]:
    """Convenience wrapper extracting value, date, and sector arrays from event dicts."""
    return two_way_clustered_se(
        [float(r[value_key]) for r in records],
        [r[date_key] for r in records],
        [r[sector_key] for r in records],
        use_t_dist=use_t_dist,
    )


def _validate_p_values(p_values: Sequence[float]) -> list[float]:
    clean: list[float] = []
    for p in p_values:
        pf = float(p)
        if not math.isfinite(pf) or pf < 0.0 or pf > 1.0:
            raise ValueError(f"Invalid p-value {p!r}: must be finite and in [0, 1]")
        clean.append(pf)
    return clean


def holm_bonferroni(
    p_values: Sequence[float] | Mapping[str, float],
) -> list[float] | dict[str, float]:
    """Step-down Holm-Bonferroni FWER-adjusted p-values in original input order.

    Hypothesis i is rejected at family-wise error rate alpha iff ``adj_p[i] <= alpha``.
    Accepts either a sequence of p-values (returning a list) or a mapping of
    hypothesis names to p-values (returning a dict with matching key order).
    """
    if isinstance(p_values, Mapping):
        keys = list(p_values.keys())
        adj = holm_bonferroni([p_values[k] for k in keys])
        assert isinstance(adj, list)
        return dict(zip(keys, adj))

    clean = _validate_p_values(p_values)
    m = len(clean)
    if m == 0:
        return []

    order = sorted(range(m), key=lambda idx: clean[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        scaled = (m - rank) * clean[orig_idx]
        if scaled > running_max:
            running_max = scaled
        adjusted[orig_idx] = min(1.0, running_max)
    return adjusted


def benjamini_hochberg_fdr(
    p_values: Sequence[float] | Mapping[str, float],
) -> list[float] | dict[str, float]:
    """Step-up Benjamini-Hochberg (1995) FDR-adjusted q-values in original order.

    Hypothesis i is rejected at false discovery rate q iff ``q_val[i] <= q``.
    Accepts either a sequence of p-values (returning a list) or a mapping of
    hypothesis names to p-values (returning a dict with matching key order).
    """
    if isinstance(p_values, Mapping):
        keys = list(p_values.keys())
        adj = benjamini_hochberg_fdr([p_values[k] for k in keys])
        assert isinstance(adj, list)
        return dict(zip(keys, adj))

    clean = _validate_p_values(p_values)
    m = len(clean)
    if m == 0:
        return []

    order = sorted(range(m), key=lambda idx: clean[idx])
    adjusted = [0.0] * m
    running_min = 1.0
    for rev_pos in range(m - 1, -1, -1):
        orig_idx = order[rev_pos]
        rank_1based = rev_pos + 1
        scaled = (m / rank_1based) * clean[orig_idx]
        if scaled < running_min:
            running_min = scaled
        adjusted[orig_idx] = min(1.0, running_min)
    return adjusted
