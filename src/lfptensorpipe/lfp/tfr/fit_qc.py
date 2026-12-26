"""Model-specific post-fit quality checks for spectral decomposition."""

import math
import numpy as np

KNEE = "knee_frequency_range_hz"
SHARE = "min_power_law_contribution_pct"


def defaults():
    return {
        "fixed": {"exponent_range": [0.1, 5.0], "offset_range": None},
        "knee": {"exponent_range": [0.1, 8.0], "offset_range": None, KNEE: None},
        "fixed_floor": {"exponent_range": [0.1, 8.0], "offset_range": None, SHARE: 1.0},
    }


def validate_fit_qc(settings):
    allowed = defaults()
    if not isinstance(settings, dict) or settings.keys() - allowed.keys():
        raise ValueError("fit_qc requires settings keyed by aperiodic mode.")
    for mode, rules in settings.items():
        if not isinstance(rules, dict) or rules.keys() - allowed[mode].keys():
            raise ValueError(f"Unsupported fit_qc settings for {mode}.")
        for key, value in rules.items():
            if value is None or (key == KNEE and value == "fit_range"):
                continue
            if key == SHARE:
                if type(value) not in (float, int) or not 0 <= value <= 100:
                    raise ValueError("Minimum power-law contribution must be 0–100%.")
            elif (
                not isinstance(value, list)
                or len(value) != 2
                or not all(type(v) in (int, float) and math.isfinite(v) for v in value)
                or value[0] >= value[1]
                or (key == KNEE and value[0] <= 0)
            ):
                raise ValueError(
                    f"Invalid fit_qc {key}. Enter increasing finite bounds, positive for knee frequency."
                )
    return settings


def active_rules(settings, mode):
    return {k: v for k, v in settings.get(mode, {}).items() if v is not None}


def fit_diagnostics(params, names, mode, rules, threshold, grid, eligible):
    """Compute reasons before masking. Each Boolean plane is epoch x channel x time."""
    fields = dict(zip(names, params.transpose(2, 0, 1, 3)))
    b, x, r = (fields[k] for k in ("offset", "exponent", "gof_rsquared"))
    eligible = np.broadcast_to(eligible, x.shape)
    valid = np.isfinite(params).all(axis=2) & eligible
    reasons = {"failed_fit": eligible & ~valid, "low_r2": valid & (r < threshold)}
    for name in ("exponent", "offset"):
        if name + "_range" in rules:
            lo, hi = rules[name + "_range"]
            reasons[name + "_low"] = valid & (fields[name] < lo)
            reasons[name + "_high"] = valid & (fields[name] > hi)
    if mode == "fixed_floor":
        floor = fields["floor"]
        reasons["invalid_floor_model"] = valid & ((floor < 0) | (x <= 0))
        pct = rules.get(SHARE, 0)
        if pct:
            # Compare log power odds to avoid underflow in 10**offset.
            positive = valid & (floor > 0)
            low = positive.copy()
            if pct < 100:
                low[positive] = b[positive] - x[positive] * np.log10(
                    grid[0]
                ) - np.log10(floor[positive]) < math.log10(pct / (100 - pct))
            reasons["low_power_law_contribution"] = low
    if mode == "knee":
        knee = fields["knee"]
        reasons["negative_knee"] = valid & (knee < 0)
        if KNEE in rules:
            lo, hi = (grid[0], grid[-1]) if rules[KNEE] == "fit_range" else rules[KNEE]
            positive = valid & (knee > 0) & (x > 0)
            outside = valid & ~positive
            log_k = np.log(knee[positive])
            outside[positive] = (log_k < x[positive] * np.log(lo)) | (
                log_k > x[positive] * np.log(hi)
            )
            reasons["knee_frequency"] = outside
    passed = eligible & ~np.logical_or.reduce(list(reasons.values()))
    summary = {key: int(flag.sum()) for key, flag in reasons.items()}
    summary.update(
        eligible=int(eligible.sum()),
        rejected=int(eligible.sum() - passed.sum()),
        retained=int(passed.sum()),
    )
    return dict(
        fit_parameters=params,
        fit_valid_mask=valid,
        fit_qc_mask=passed,
        fit_qc_reason=reasons,
        fit_qc_summary=summary,
    )
