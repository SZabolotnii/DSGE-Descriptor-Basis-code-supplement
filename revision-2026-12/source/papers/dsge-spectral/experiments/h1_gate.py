"""H1 go/no-go gate — do across-bin moments separate classes?

Per spec §9: take labelled signals, compute log-spectral-profile across bins
per frame, measure higher moments, test whether they discriminate classes.
ANOVA (parametric) + Kruskal-Wallis (rank-based, robust) per moment.

**Unit of analysis = the signal group, not the frame.** Frames from one
signal share the same generated spectral template and are strongly
correlated; testing them as independent samples is pseudoreplication and
inflates significance (n = #frames instead of n = #signals). So we first
aggregate each moment to one value per group (mean of the moment over that
group's frames), then run the tests on the independent group-level samples.
Frame-level numbers are still reported for transparency, but the **verdict
is taken from the group-level tests**.

The gate passes if at least one moment clears ``p < 1e-6`` *at group level*.
The threshold stays strict because effect sizes (η²) of a real
class-separating moment should be large; a borderline 0.05 on a few hundred
groups would not be a confident go.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats as sps

from synthetic import CLASS_NAMES, make_dataset
from features import (
    class_moment_summary,
    spectral_statistics,
    stack_signal_profiles,
)


STAT_NAMES = ["flatness", "entropy", "centroid", "skewness", "kurtosis"]
GATE_P_THRESHOLD = 1e-6


def per_moment_tests(stats_samples: np.ndarray, y_samples: np.ndarray) -> dict:
    """ANOVA and Kruskal-Wallis per moment across classes.

    ``stats_samples`` is (n_samples, n_moments) and ``y_samples`` the matching
    labels — works identically for frame-level or group-level samples; the
    caller decides the unit of analysis.
    """
    classes = np.unique(y_samples)
    result = {}
    for j, name in enumerate(STAT_NAMES):
        groups = [stats_samples[y_samples == c, j] for c in classes]
        f_stat, p_anova = sps.f_oneway(*groups)
        h_stat, p_kw = sps.kruskal(*groups)
        # Eta-squared as a quick effect-size estimator.
        grand = stats_samples[:, j].mean()
        ss_between = sum(g.size * (g.mean() - grand) ** 2 for g in groups)
        ss_total = ((stats_samples[:, j] - grand) ** 2).sum()
        eta_sq = float(ss_between / ss_total) if ss_total > 0 else 0.0
        result[name] = dict(
            F=float(f_stat), p_anova=float(p_anova),
            H=float(h_stat), p_kw=float(p_kw),
            eta_sq=eta_sq,
        )
    return result


def aggregate_to_group(stats_frame: np.ndarray, y_frame: np.ndarray,
                       g_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collapse frame-level moments to one mean row per signal group.

    Returns ``(stats_group, y_group)`` where each row is the mean moment
    vector over one group's frames, and ``y_group`` its (constant) class
    label. This makes the units of the H1 test independent, fixing the
    pseudoreplication that frame-level testing introduces.
    """
    uniq = np.unique(g_frame)
    stats_group = np.empty((uniq.size, stats_frame.shape[1]), dtype=np.float64)
    y_group = np.empty(uniq.size, dtype=np.int64)
    for i, gid in enumerate(uniq):
        mask = g_frame == gid
        stats_group[i] = stats_frame[mask].mean(axis=0)
        # Class label is constant within a group by construction.
        y_group[i] = int(y_frame[mask][0])
    return stats_group, y_group


def run_h1(out_dir: Path | None = None, seed: int = 2026,
           n_per_class: int = 300, n_samples: int = 4096,
           n_fft: int = 256, hop: int = 128,
           snr_db: float = 20.0) -> dict:
    """Run the H1 gate and (optionally) write results/h1_gate.json."""
    ds = make_dataset(
        n_per_class=n_per_class, n_samples=n_samples,
        snr_db=snr_db, seed=seed,
    )
    profiles, y_frame, g_frame = stack_signal_profiles(
        ds["X"], ds["y"], ds["groups"], fs=ds["fs"], n_fft=n_fft, hop=hop,
    )
    stats_frame = spectral_statistics(profiles)

    # Frame-level tests (kept for transparency; NOT used for the verdict —
    # they are pseudoreplicated and over-significant by design).
    tests_frame = per_moment_tests(stats_frame, y_frame)

    # Group-level tests (the honest unit of analysis → drives the verdict).
    stats_group, y_group = aggregate_to_group(stats_frame, y_frame, g_frame)
    tests_group = per_moment_tests(stats_group, y_group)
    moment_summary = class_moment_summary(profiles, y_frame)

    # Verdict from the GROUP-level Kruskal-Wallis (rank-based, robust).
    best_name = min(tests_group, key=lambda nm: tests_group[nm]["p_kw"])
    best_p = tests_group[best_name]["p_kw"]
    passed = best_p < GATE_P_THRESHOLD

    out = dict(
        spec="H1 go/no-go: across-bin moments separate classes? (group-level)",
        threshold_p=GATE_P_THRESHOLD,
        unit_of_analysis="signal-group (frame-level shown for reference only)",
        n_frames_total=int(stats_frame.shape[0]),
        n_groups_total=int(stats_group.shape[0]),
        n_classes=int(len(np.unique(y_frame))),
        per_class_n_frames={
            int(c): int((y_frame == c).sum()) for c in np.unique(y_frame)
        },
        per_class_n_groups={
            int(c): int((y_group == c).sum()) for c in np.unique(y_group)
        },
        class_names=CLASS_NAMES,
        per_moment_tests=tests_group,
        per_moment_tests_frame_level=tests_frame,
        best_moment=best_name,
        best_p_value=float(best_p),
        passed=bool(passed),
        per_class_moment_means=moment_summary,
        seed=seed,
        snr_db=snr_db,
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "h1_gate.json").write_text(json.dumps(out, indent=2))

    return out


def _fmt(p: float) -> str:
    return f"{p:.3e}" if p < 1e-4 else f"{p:.4f}"


def print_summary(res: dict) -> None:
    print(f"\n=== H1 gate — GROUP-level ({res['n_groups_total']} groups from "
          f"{res['n_frames_total']} frames, {res['n_classes']} classes) ===")
    print(f"{'moment':<12} {'F':>9} {'p_anova':>11} {'H':>9} {'p_kw':>11} {'η²':>7}")
    for nm in STAT_NAMES:
        t = res["per_moment_tests"][nm]
        print(f"{nm:<12} {t['F']:>9.2f} {_fmt(t['p_anova']):>11} "
              f"{t['H']:>9.2f} {_fmt(t['p_kw']):>11} {t['eta_sq']:>7.3f}")
    verdict = "PASS" if res["passed"] else "FAIL"
    print(f"\nH1 {verdict}: best moment = {res['best_moment']}, "
          f"group-level p_kw = {_fmt(res['best_p_value'])} "
          f"(threshold = {res['threshold_p']:.0e})")


if __name__ == "__main__":
    import sys
    base = Path(__file__).resolve().parent.parent
    res = run_h1(out_dir=base / "results")
    print_summary(res)
    sys.exit(0 if res["passed"] else 1)
