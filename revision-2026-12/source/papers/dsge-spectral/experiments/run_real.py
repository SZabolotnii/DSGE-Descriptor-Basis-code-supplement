"""Real-data §9 gate + H1–H4 over DroneRF (Zenodo 4264467, 2G band, 11 classes).

This is the §9 gate the spec calls for, executed on the actual RF data the
synthetic complex was a stand-in for. Same metrics, same toolkit, same
verification protocol — only the dataset changes from designed-shape
Monte-Carlo signals to recorded interleaved-int16 IQ at fs=120 MHz, fc=2.44
GHz from 11 distinct drone controllers/airframes.

Outputs to ``results/real/`` to keep the synthetic and real artefacts side
by side.
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats as sps
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

_TOOLKIT = Path(__file__).resolve().parents[3] / "infra" / "dsge-toolkit" / "scripts"
if str(_TOOLKIT) not in sys.path:
    sys.path.insert(0, str(_TOOLKIT))

from dsge_pipeline import patp_alpha_sweep, run_dsge_pipeline  # noqa: E402
from kunchenko_features import DSGEFeatureExtractor  # noqa: E402
from splits import grouped_split, leakage_audit  # noqa: E402
from verify_dsge import bootstrap_compare  # noqa: E402

from features import spectral_statistics, stft_log_profile  # noqa: E402
from real_data import (  # noqa: E402
    build_real_dataset, read_iq_window, discover_2g_recordings, group_id_for,
)
from synthetic import apply_cfo  # noqa: E402


STAT_NAMES = ["flatness", "entropy", "centroid", "skewness", "kurtosis"]
PCA_DIM_POSITION = 20
BASIS_GRID = ["polynomial", "fractional", "trigonometric", "robust"]
ALPHA_GRID = np.linspace(0.0, 1.0, 21)


def _classifier() -> LogisticRegression:
    return LogisticRegression(max_iter=2000, n_jobs=1)


def _fit_lr(feat, y):
    sc = StandardScaler().fit(feat)
    return sc, _classifier().fit(sc.transform(feat), y)


def _predict(feat, sc, clf):
    return clf.predict(sc.transform(feat))


def _f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="macro"))


def _acc(y_true, y_pred):
    return float(accuracy_score(y_true, y_pred))


def _topk_stats(stats_train, y_train, k):
    classes = np.unique(y_train)
    F = []
    for j in range(stats_train.shape[1]):
        gs = [stats_train[y_train == c, j] for c in classes]
        F.append(float(sps.f_oneway(*gs).statistic))
    return list(np.argsort(F)[::-1][:k])


def _fmt_p(p: float) -> str:
    return f"{p:.3e}" if p < 1e-4 else f"{p:.4f}"


# ============================ H1 — gate =============================== #

def _moment_tests(stats_samples, y_samples) -> dict:
    classes = np.unique(y_samples)
    per_moment = {}
    for j, nm in enumerate(STAT_NAMES):
        gs = [stats_samples[y_samples == c, j] for c in classes]
        f_stat, p_anova = sps.f_oneway(*gs)
        h_stat, p_kw = sps.kruskal(*gs)
        grand = stats_samples[:, j].mean()
        ss_b = sum(g.size * (g.mean() - grand) ** 2 for g in gs)
        ss_t = ((stats_samples[:, j] - grand) ** 2).sum()
        eta_sq = float(ss_b / ss_t) if ss_t > 0 else 0.0
        per_moment[nm] = dict(
            F=float(f_stat), p_anova=float(p_anova),
            H=float(h_stat), p_kw=float(p_kw), eta_sq=eta_sq,
        )
    return per_moment


def run_h1_real(profiles, y_frame, g_frame) -> dict:
    """H1 at the GROUP level (per-time-block mean moments) to avoid the
    pseudoreplication of testing correlated frames as independent samples."""
    stats_frame = spectral_statistics(profiles)
    # Aggregate to one mean-moment row per (recording, time-block) group.
    uniq = np.unique(g_frame)
    stats_group = np.empty((uniq.size, stats_frame.shape[1]), dtype=np.float64)
    y_group = np.empty(uniq.size, dtype=np.int64)
    for i, gid in enumerate(uniq):
        mask = g_frame == gid
        stats_group[i] = stats_frame[mask].mean(axis=0)
        y_group[i] = int(y_frame[mask][0])

    per_moment = _moment_tests(stats_group, y_group)
    per_moment_frame = _moment_tests(stats_frame, y_frame)
    best = min(per_moment, key=lambda nm: per_moment[nm]["p_kw"])
    return dict(
        unit_of_analysis="signal-group (frame-level shown for reference)",
        per_moment_tests=per_moment,
        per_moment_tests_frame_level=per_moment_frame,
        best_moment=best,
        best_p_value=float(per_moment[best]["p_kw"]),
        passed=bool(per_moment[best]["p_kw"] < 1e-6),
        n_frames=int(stats_frame.shape[0]),
        n_groups=int(stats_group.shape[0]),
        n_classes=int(len(np.unique(y_group))),
    )


# ============================ H2 — basis grid + PATP ===================== #

def run_h2_real(profiles, y_frame, g_frame, n_classes, seed: int = 2026,
                bootstrap_R: int = 1000) -> dict:
    train_idx, test_idx = grouped_split(
        profiles.shape[0], groups=g_frame, test_size=0.3, random_state=seed,
    )
    audit = leakage_audit(train_idx, test_idx, groups=g_frame)
    X_tr, X_te = profiles[train_idx], profiles[test_idx]
    y_tr, y_te = y_frame[train_idx], y_frame[test_idx]
    g_tr = g_frame[train_idx]

    # Inner split for PATP α selection (no test double-dipping).
    inner_tr_rel, inner_val_rel = grouped_split(
        X_tr.shape[0], groups=g_tr, test_size=0.25, random_state=seed + 10,
    )
    X_tri, y_tri = X_tr[inner_tr_rel], y_tr[inner_tr_rel]
    X_val, y_val = X_tr[inner_val_rel], y_tr[inner_val_rel]

    # ---- Fixed-stat top-K baseline (K = n_classes) ----
    stats_tr = spectral_statistics(X_tr)
    stats_te = spectral_statistics(X_te)
    k_budget = min(n_classes, stats_tr.shape[1])
    top_idx = _topk_stats(stats_tr, y_tr, k=k_budget)
    chosen_stats = [STAT_NAMES[i] for i in top_idx]
    sc_stat, clf_stat = _fit_lr(stats_tr[:, top_idx], y_tr)
    y_pred_stat = _predict(stats_te[:, top_idx], sc_stat, clf_stat)
    f1_stat = _f1(y_te, y_pred_stat)
    acc_stat = _acc(y_te, y_pred_stat)

    # ---- Discrete basis grid (poly/frac/trig/robust) ----
    # ALL selection happens on the inner-validation split; outer-test numbers
    # are recorded for transparency only. This removes the test-set
    # double-dipping flagged in the adversarial review.
    basis_rows = []
    best_disc = None
    for basis in BASIS_GRID:
        res_inner = run_dsge_pipeline(
            X_train=X_tri, y_train=y_tri, X_test=X_val, y_test=y_val,
            basis=basis, n=3, ridge=0.01,
            standardize=True, classifier=_classifier(),
        )
        val_f1 = float(res_inner["main"].macro_f1)
        res_outer = run_dsge_pipeline(
            X_train=X_tr, y_train=y_tr, X_test=X_te, y_test=y_te,
            basis=basis, n=3, ridge=0.01,
            standardize=True, classifier=_classifier(),
        )
        m = res_outer["main"]
        row = dict(
            basis=basis,
            val_macro_f1=val_f1,
            test_accuracy=float(m.accuracy),
            test_macro_f1=float(m.macro_f1),
            macro_f1=float(m.macro_f1),  # alias for toolkit verification_report
            feature_dim=int(m.feature_dim),
            max_cond_F=float(max(m.cond_numbers.values())) if m.cond_numbers else 0.0,
        )
        basis_rows.append(row)
        if best_disc is None or row["val_macro_f1"] > best_disc["val_macro_f1"]:
            best_disc = row

    # ---- PATP α-sweep at n in {3, 5, 7}: α AND n both selected on inner ----
    patp_rows = []
    best_patp_overall = None
    for n_dsge in (3, 5, 7):
        sweep = patp_alpha_sweep(
            X_train=X_tri, y_train=y_tri,
            X_test=X_val, y_test=y_val,
            n=n_dsge, ridge=0.01,
            alphas=ALPHA_GRID, classifier=_classifier(),
            standardize=True,
        )
        alpha_star = float(sweep["best_alpha"])
        val_f1 = float(sweep["best_macro_f1"])
        # Outer-test number for transparency only (not used for selection).
        sc_dsge = StandardScaler().fit(X_tr)
        ext = DSGEFeatureExtractor(basis="patp", n=n_dsge,
                                    alpha=alpha_star, ridge=0.01)
        feat_tr = ext.fit_transform(sc_dsge.transform(X_tr), y_tr)
        feat_te = ext.transform(sc_dsge.transform(X_te))
        sc_lr, clf_lr = _fit_lr(feat_tr, y_tr)
        y_pred_patp = _predict(feat_te, sc_lr, clf_lr)
        f1_patp = _f1(y_te, y_pred_patp)
        cond = {int(k): float(v) for k, v in ext.conditioning_report.items()}
        row = dict(
            n=n_dsge,
            alpha_star=alpha_star,
            val_macro_f1=val_f1,
            test_accuracy=_acc(y_te, y_pred_patp),
            test_macro_f1=f1_patp,
            cond_per_class=cond,
            sweep_alphas=[float(a) for a in ALPHA_GRID],
            sweep_macro_f1=[float(v) for v in sweep["macro_f1"]],
        )
        patp_rows.append(row)
        if best_patp_overall is None or row["val_macro_f1"] > best_patp_overall["val_macro_f1"]:
            best_patp_overall = row
            best_patp_features = (feat_tr, feat_te, y_pred_patp,
                                   sc_dsge, ext, sc_lr, clf_lr)

    # Single frozen H2 winner: discrete-vs-PATP decided on inner-VAL macro-F1.
    if best_disc["val_macro_f1"] >= best_patp_overall["val_macro_f1"]:
        sc_dsge = StandardScaler().fit(X_tr)
        ext = DSGEFeatureExtractor(basis=best_disc["basis"], n=3, ridge=0.01)
        feat_tr = ext.fit_transform(sc_dsge.transform(X_tr), y_tr)
        feat_te = ext.transform(sc_dsge.transform(X_te))
        sc_lr, clf_lr = _fit_lr(feat_tr, y_tr)
        y_pred_dsge = _predict(feat_te, sc_lr, clf_lr)
        h2_winner = dict(kind="discrete", basis=best_disc["basis"], n=3,
                         alpha=None,
                         val_macro_f1=best_disc["val_macro_f1"],
                         macro_f1=best_disc["test_macro_f1"],
                         accuracy=best_disc["test_accuracy"])
        best_feat = (feat_tr, feat_te, y_pred_dsge, sc_dsge, ext, sc_lr, clf_lr)
    else:
        feat_tr, feat_te, y_pred_dsge, sc_dsge, ext, sc_lr, clf_lr = best_patp_features
        h2_winner = dict(kind="patp", basis="patp",
                         n=best_patp_overall["n"],
                         alpha=best_patp_overall["alpha_star"],
                         val_macro_f1=best_patp_overall["val_macro_f1"],
                         macro_f1=best_patp_overall["test_macro_f1"],
                         accuracy=best_patp_overall["test_accuracy"])
        best_feat = best_patp_features

    # Bootstrap on the UNTOUCHED outer test for the frozen winner only.
    bs_h2 = bootstrap_compare(
        y_true=y_te, y_pred_baseline=y_pred_stat, y_pred_hybrid=y_pred_dsge,
        R=bootstrap_R, metric="macro_f1", seed=seed,
    )
    h2_pass = bool(bs_h2["significant"] and bs_h2["delta"] > 0)

    # ---- H4 — position-aware (PCA) + hybrid ----
    sc_pos = StandardScaler().fit(X_tr)
    pca = PCA(n_components=PCA_DIM_POSITION, random_state=seed)
    feat_pos_tr = pca.fit_transform(sc_pos.transform(X_tr))
    feat_pos_te = pca.transform(sc_pos.transform(X_te))
    pca_var = float(pca.explained_variance_ratio_.sum())
    sc_pos_lr, clf_pos = _fit_lr(feat_pos_tr, y_tr)
    y_pred_pos = _predict(feat_pos_te, sc_pos_lr, clf_pos)
    f1_pos = _f1(y_te, y_pred_pos)

    feat_hyb_tr = np.concatenate([feat_tr, feat_pos_tr], axis=1)
    feat_hyb_te = np.concatenate([feat_te, feat_pos_te], axis=1)
    sc_hyb, clf_hyb = _fit_lr(feat_hyb_tr, y_tr)
    y_pred_hyb = _predict(feat_hyb_te, sc_hyb, clf_hyb)
    f1_hyb = _f1(y_te, y_pred_hyb)
    bs_h4 = bootstrap_compare(
        y_true=y_te, y_pred_baseline=y_pred_pos, y_pred_hybrid=y_pred_hyb,
        R=bootstrap_R, metric="macro_f1", seed=seed + 1,
    )
    h4_pass = bool(bs_h4["significant"] and bs_h4["delta"] > 0)

    # ---- H4★ — full stack vs stat+pos baseline ----
    feat_base_tr = np.concatenate([stats_tr[:, top_idx], feat_pos_tr], axis=1)
    feat_base_te = np.concatenate([stats_te[:, top_idx], feat_pos_te], axis=1)
    feat_full_tr = np.concatenate([feat_tr, stats_tr[:, top_idx], feat_pos_tr], axis=1)
    feat_full_te = np.concatenate([feat_te, stats_te[:, top_idx], feat_pos_te], axis=1)
    sc_base, clf_base = _fit_lr(feat_base_tr, y_tr)
    sc_full, clf_full = _fit_lr(feat_full_tr, y_tr)
    y_pred_base = _predict(feat_base_te, sc_base, clf_base)
    y_pred_full = _predict(feat_full_te, sc_full, clf_full)
    f1_base = _f1(y_te, y_pred_base)
    f1_full = _f1(y_te, y_pred_full)
    bs_h4s = bootstrap_compare(
        y_true=y_te, y_pred_baseline=y_pred_base, y_pred_hybrid=y_pred_full,
        R=bootstrap_R, metric="macro_f1", seed=seed + 2,
    )
    h4s_pass = bool(bs_h4s["significant"] and bs_h4s["delta"] > 0)

    return dict(
        n_train=int(train_idx.size), n_test=int(test_idx.size),
        leakage_audit=audit,
        fixed_stat=dict(chosen=chosen_stats, macro_f1=f1_stat, accuracy=acc_stat,
                        feature_dim=int(k_budget)),
        basis_grid=basis_rows,
        patp=patp_rows,
        winner=h2_winner,
        h2=dict(
            dsge_macro_f1=float(h2_winner["macro_f1"]),
            stat_macro_f1=f1_stat,
            bootstrap=bs_h2,
            passed=h2_pass,
            verdict="PASS" if h2_pass else "FAIL",
        ),
        position_aware=dict(
            pca_dim=PCA_DIM_POSITION,
            pca_explained_variance_ratio_sum=pca_var,
            macro_f1=f1_pos,
        ),
        hybrid=dict(macro_f1=f1_hyb),
        h4=dict(
            bootstrap=bs_h4,
            passed=h4_pass,
            verdict="PASS" if h4_pass else "FAIL",
        ),
        h4_strict=dict(
            baseline_macro_f1=f1_base,
            full_macro_f1=f1_full,
            bootstrap=bs_h4s,
            passed=h4s_pass,
            verdict="PASS" if h4s_pass else "FAIL",
        ),
        # cache for H3 reuse:
        _split_keys=dict(train_idx=train_idx.tolist(), test_idx=test_idx.tolist()),
    )


# ============================ H3 — controlled CFO on real test signals == #

def run_h3_real(ds: dict, h2_result: dict, seed: int = 2026,
                cfo_bins_sweep=(0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
                bootstrap_R: int = 1000) -> dict:
    """Controlled CFO sweep on real signals.

    The dataset is rebuilt by drawing *fresh* raw-IQ windows for a held-out
    set of recording time-blocks (the H2 test groups, identified via
    h2_result["_split_keys"]), so we can apply ``apply_cfo`` directly to
    raw I/Q before STFT — analogous to the synthetic H3.

    For tractability we only refit and evaluate three pipelines: DSGE
    (winning H2 config), fixed-stat top-K (same as H2), and raw-bin
    position-aware (255 log-bins, the maximally bin-coded baseline).
    """
    fs = float(ds["fs"])
    n_fft = int(ds["n_fft"])
    hop = int(ds["hop"])
    bin_width_hz = fs / n_fft
    recordings = discover_2g_recordings()

    # Train artefacts come from H2 dataset frames at the same groups; rebuild
    # the training-side feature extractors here. We refit on the same train
    # frame matrix used by H2 (we still have ds and the index).
    train_idx = np.asarray(h2_result["_split_keys"]["train_idx"], dtype=np.int64)
    test_idx = np.asarray(h2_result["_split_keys"]["test_idx"], dtype=np.int64)
    profiles = ds["profiles"]
    y = ds["y"]
    g = ds["groups"]

    X_tr = profiles[train_idx]
    y_tr = y[train_idx]
    # ---- Train side: DSGE (winner config) + fixed-stat + raw-bin ----
    winner = h2_result["winner"]
    sc_dsge = StandardScaler().fit(X_tr)
    if winner["kind"] == "patp":
        ext = DSGEFeatureExtractor(basis="patp", n=int(winner["n"]),
                                    alpha=float(winner["alpha"]), ridge=0.01)
    else:
        ext = DSGEFeatureExtractor(basis=winner["basis"], n=3, ridge=0.01)
    feat_dsge_tr = ext.fit_transform(sc_dsge.transform(X_tr), y_tr)
    sc_lr_dsge, clf_dsge = _fit_lr(feat_dsge_tr, y_tr)

    stats_tr = spectral_statistics(X_tr)
    top_idx = _topk_stats(stats_tr, y_tr, k=ds["n_classes"])
    chosen_stats = [STAT_NAMES[i] for i in top_idx]
    sc_stat, clf_stat = _fit_lr(stats_tr[:, top_idx], y_tr)

    sc_raw = StandardScaler().fit(X_tr)
    clf_raw = _classifier().fit(sc_raw.transform(X_tr), y_tr)

    # ---- Test side: pick a small batch of TEST groups, draw fresh raw IQ
    # for each, apply CFO sweep, STFT, classify. We use only the test-side
    # group ids to avoid contaminating with frames that the H2 test split
    # didn't include.
    test_groups = np.unique(g[test_idx])
    # For tractability, draw at most ``n_windows_per_test_group`` raw windows
    # per test group. Re-derive (file, block) from the group hashing was
    # one-way; instead we cherry-pick from the originally-discovered
    # recordings deterministically.
    rng = np.random.default_rng(seed + 5)
    n_groups_per_class = 2
    n_windows_per_group = 25
    win_samples = ds["win_samples"]

    # Build a fresh per-class catalogue of (recording, block_idx) tuples for
    # the same time-block structure used by build_real_dataset, then keep
    # only those whose hashed id appears in the H2 test_groups set.
    test_group_set = set(int(v) for v in test_groups)
    fresh_windows: list[tuple[np.ndarray, int]] = []  # (iq, class_id)
    label_to_id = {name: i for i, name in enumerate(ds["class_names"])}
    n_time_blocks = ds["n_time_blocks"]

    for rec_idx, rec in enumerate(recordings):
        cid = label_to_id[rec.class_label]
        block_size = rec.n_complex // n_time_blocks
        # Find test-block ids for this recording (deterministic id, must match
        # build_real_dataset's group_id_for).
        candidate_blocks = []
        for b in range(n_time_blocks):
            gid = group_id_for(rec_idx, b, n_time_blocks)
            if gid in test_group_set:
                candidate_blocks.append(b)
        if not candidate_blocks:
            continue
        rng.shuffle(candidate_blocks)
        for b in candidate_blocks[:n_groups_per_class]:
            block_start = b * block_size
            block_end = (b + 1) * block_size - win_samples
            for _ in range(n_windows_per_group):
                s = int(rng.integers(block_start, block_end + 1))
                iq = read_iq_window(rec.path, start_sample=s,
                                     sample_count=win_samples)
                fresh_windows.append((iq, cid))

    if not fresh_windows:
        raise RuntimeError("No CFO-sweep test windows assembled.")

    # ---- Sweep ----
    sweep_rows = []
    for cfo_bins in cfo_bins_sweep:
        df_hz = cfo_bins * bin_width_hz
        prof_list, y_list = [], []
        for iq, cid in fresh_windows:
            if df_hz != 0.0:
                iq_p = apply_cfo(iq, fs, df_hz)
            else:
                iq_p = iq
            p = stft_log_profile(iq_p, fs=fs, n_fft=n_fft, hop=hop)
            mask = p.std(axis=1) >= ds["energy_std_thresh"]
            if not np.any(mask):
                continue
            prof_list.append(p[mask])
            y_list.append(np.full(int(mask.sum()), cid, dtype=np.int64))
        X_te_cfo = np.concatenate(prof_list, axis=0)
        y_te_cfo = np.concatenate(y_list, axis=0)

        feat_dsge_te = ext.transform(sc_dsge.transform(X_te_cfo))
        yp_dsge = _predict(feat_dsge_te, sc_lr_dsge, clf_dsge)
        feat_stat_te = spectral_statistics(X_te_cfo)[:, top_idx]
        yp_stat = _predict(feat_stat_te, sc_stat, clf_stat)
        yp_raw = clf_raw.predict(sc_raw.transform(X_te_cfo))

        sweep_rows.append(dict(
            cfo_bins=float(cfo_bins), cfo_hz=float(df_hz),
            n_test_frames=int(X_te_cfo.shape[0]),
            dsge=dict(accuracy=_acc(y_te_cfo, yp_dsge),
                      macro_f1=_f1(y_te_cfo, yp_dsge)),
            fixed_stat=dict(accuracy=_acc(y_te_cfo, yp_stat),
                            macro_f1=_f1(y_te_cfo, yp_stat)),
            position_raw=dict(accuracy=_acc(y_te_cfo, yp_raw),
                              macro_f1=_f1(y_te_cfo, yp_raw)),
        ))

    base = sweep_rows[0]
    def retention(rows, key):
        vals = [r[key]["macro_f1"] / max(base[key]["macro_f1"], 1e-9)
                for r in rows if r["cfo_bins"] >= 1.0]
        return float(np.mean(vals)) if vals else 0.0
    auc_dsge = float(np.mean([r["dsge"]["macro_f1"] for r in sweep_rows]))
    auc_stat = float(np.mean([r["fixed_stat"]["macro_f1"] for r in sweep_rows]))
    auc_raw = float(np.mean([r["position_raw"]["macro_f1"] for r in sweep_rows]))
    dsge_ret = retention(sweep_rows, "dsge")
    stat_ret = retention(sweep_rows, "fixed_stat")
    raw_ret = retention(sweep_rows, "position_raw")

    dominates_raw = all(
        r["dsge"]["macro_f1"] > r["position_raw"]["macro_f1"]
        for r in sweep_rows if r["cfo_bins"] >= 1.0
    )
    h3_pass = bool(dsge_ret >= 0.85 and dominates_raw)

    return dict(
        bin_width_hz=bin_width_hz,
        chance_accuracy=1.0 / ds["n_classes"],
        winner=winner,
        chosen_stats=chosen_stats,
        sweep=sweep_rows,
        retention=dict(dsge=dsge_ret, fixed_stat=stat_ret, position_raw=raw_ret),
        mean_f1=dict(dsge=auc_dsge, fixed_stat=auc_stat, position_raw=auc_raw),
        h3=dict(
            passed=h3_pass,
            verdict="PASS" if h3_pass else "FAIL",
        ),
    )


# ============================ Report writer =============================== #

def write_report(ds, h1, h2, h3, out_path: Path) -> None:
    lines = []
    add = lines.append
    add("# DSGE-Spectral — Real-data verification report (DroneRF 2G)")
    add("")
    add(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
    add(f"Spec: `Spec-DSGE-Spectral.md` (v0.1, 2026-05-17), §9 gate on real RF.")
    add(f"Data: Zenodo 4264467 DroneRF (2G band, 11 classes, "
        f"fs={ds['fs']/1e6:.1f} MHz, fc=2.44 GHz), see `experiments/real_data.py`.")
    add(f"Master seed: 2026 • Bootstrap R: 1000 • Classifier: LogisticRegression(max_iter=2000)")
    add("")

    add("## Dataset")
    add("")
    add(f"- Classes: {ds['n_classes']} (`{ds['class_names']}`)")
    add(f"- Frames after energy filter (std≥{ds['energy_std_thresh']}): "
        f"{ds['profiles'].shape[0]} • bins per frame: {ds['profiles'].shape[1]}")
    add(f"- Per-class frames: {ds['per_class_kept']}")
    add(f"- Time-blocks per recording: {ds['n_time_blocks']} • "
        f"unique groups: {len(np.unique(ds['groups']))}")
    add("")
    add("Recording manifest:")
    add("")
    add("| file | class | drawn windows | kept frames |")
    add("| --- | --- | ---: | ---: |")
    for m in ds["meta"]:
        add(f"| {m['file']} | {m['class_label']} | {m['drawn_windows']} | {m['kept_frames']} |")
    add("")

    add("## Headline verdicts")
    add("")
    add("| Hypothesis | Verdict | Headline |")
    add("| --- | --- | --- |")
    add(f"| **H1** moments separate classes | "
        f"{'PASS' if h1['passed'] else 'FAIL'} | "
        f"`{h1['best_moment']}` p_kw = {_fmt_p(h1['best_p_value'])} "
        f"(η²={h1['per_moment_tests'][h1['best_moment']]['eta_sq']:.3f}) |")
    bs = h2["h2"]["bootstrap"]
    add(f"| **H2** DSGE-best > fixed-stat top-K | {h2['h2']['verdict']} | "
        f"Δ = {bs['delta']:+.4f}, p = {_fmt_p(bs['p_value'])}, "
        f"CI = [{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}] |")
    add(f"| **H3** CFO robustness | {h3['h3']['verdict']} | "
        f"DSGE retention = {h3['retention']['dsge']:.3f} vs "
        f"raw-bin = {h3['retention']['position_raw']:.3f} |")
    bs = h2["h4"]["bootstrap"]
    add(f"| **H4** hybrid > position-aware | {h2['h4']['verdict']} | "
        f"Δ = {bs['delta']:+.4f}, p = {_fmt_p(bs['p_value'])} |")
    bs = h2["h4_strict"]["bootstrap"]
    add(f"| **H4★** DSGE adds on top of stat+pos | {h2['h4_strict']['verdict']} | "
        f"Δ = {bs['delta']:+.4f}, p = {_fmt_p(bs['p_value'])} |")
    add("")

    add(f"## H1 — go/no-go gate (group-level: {h1['n_groups']} groups from "
        f"{h1['n_frames']} frames)")
    add("")
    add("Unit of analysis is the signal-group (per-time-block mean moment), "
        "not the frame — frames from one time-block are correlated, so "
        "frame-level tests would be pseudoreplicated. Frame-level numbers are "
        "in `h1_gate.json` under `per_moment_tests_frame_level` for reference.")
    add("")
    add("| Moment | F | p_anova | H | p_kw | η² |")
    add("| --- | ---: | ---: | ---: | ---: | ---: |")
    for nm in STAT_NAMES:
        t = h1["per_moment_tests"][nm]
        add(f"| {nm} | {t['F']:.2f} | {_fmt_p(t['p_anova'])} | "
            f"{t['H']:.2f} | {_fmt_p(t['p_kw'])} | {t['eta_sq']:.3f} |")
    add("")
    add(f"Verdict: **{'PASS' if h1['passed'] else 'FAIL'}** — strongest moment "
        f"`{h1['best_moment']}` (group-level η²="
        f"{h1['per_moment_tests'][h1['best_moment']]['eta_sq']:.3f}, "
        f"p_kw={_fmt_p(h1['best_p_value'])}).")
    add("")

    add("## H2 — DSGE-profile vs fixed-stat (equal feature budget) + PATP retry")
    add("")
    add(f"Train frames: {h2['n_train']} • test frames: {h2['n_test']} • "
        f"leakage audit groups overlap: {h2['leakage_audit']['groups']['leakage']}")
    add("")
    add("### Discrete basis grid (basis selected on inner-val; test reported only)")
    add("")
    add("| basis | val macro-F1 | test macro-F1 | test acc | feat. dim | max cond(F) |")
    add("| --- | ---: | ---: | ---: | ---: | ---: |")
    for r in h2["basis_grid"]:
        add(f"| {r['basis']} | {r['val_macro_f1']:.4f} | {r['test_macro_f1']:.4f} | "
            f"{r['test_accuracy']:.4f} | {r['feature_dim']} | {r['max_cond_F']:.2e} |")
    add("")
    add("### PATP α-sweep (n and α both selected on inner-validation; "
        "test numbers reported only)")
    add("")
    add("| n | α* (inner) | val f1 | test acc | test f1 |")
    add("| ---: | ---: | ---: | ---: | ---: |")
    for r in h2["patp"]:
        add(f"| {r['n']} | {r['alpha_star']:.3f} | {r['val_macro_f1']:.4f} | "
            f"{r['test_accuracy']:.4f} | {r['test_macro_f1']:.4f} |")
    add("")
    w = h2["winner"]
    add(f"**Overall winner (selected on inner-val f1={w.get('val_macro_f1', float('nan')):.4f}):** "
        f"{w['kind']} basis={w['basis']} n={w['n']} α={w['alpha']} → "
        f"test macro-F1 = {w['macro_f1']:.4f}")
    add(f"**Fixed-stat top-{h2['fixed_stat']['feature_dim']} baseline** "
        f"({', '.join(h2['fixed_stat']['chosen'])}): macro-F1 = "
        f"{h2['fixed_stat']['macro_f1']:.4f}")
    bs = h2["h2"]["bootstrap"]
    add(f"`bootstrap_compare`: Δ = {bs['delta']:+.4f}, p = {_fmt_p(bs['p_value'])}, "
        f"CI = [{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}].")
    add(f"**Verdict (H2):** {h2['h2']['verdict']}")
    add("")

    add("## H3 — CFO robustness sweep (controlled CFO on real test windows)")
    add("")
    add(f"Bin width {h3['bin_width_hz']/1e3:.2f} kHz. Winner pipeline used "
        f"for DSGE: {h3['winner']}.")
    add("")
    add("| CFO (bins) | CFO (Hz) | n frames | DSGE | Fixed-stat | Pos-Raw |")
    add("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in h3["sweep"]:
        add(f"| {r['cfo_bins']:.2f} | {r['cfo_hz']:.0f} | "
            f"{r['n_test_frames']} | "
            f"{r['dsge']['macro_f1']:.4f} | {r['fixed_stat']['macro_f1']:.4f} | "
            f"{r['position_raw']['macro_f1']:.4f} |")
    ret = h3["retention"]
    add("")
    add("Retention at CFO ≥ 1 bin (mean f1 / baseline f1):")
    add(f"- DSGE       : **{ret['dsge']:.3f}** (mean f1 across sweep = "
        f"{h3['mean_f1']['dsge']:.4f})")
    add(f"- Fixed-stat : **{ret['fixed_stat']:.3f}** (mean = "
        f"{h3['mean_f1']['fixed_stat']:.4f})")
    add(f"- Pos-Raw    : **{ret['position_raw']:.3f}** (mean = "
        f"{h3['mean_f1']['position_raw']:.4f})")
    add(f"**Verdict (H3):** {h3['h3']['verdict']}")
    add("")

    add("## H4 / H4★")
    add("")
    add(f"- Position-aware PCA({h2['position_aware']['pca_dim']}) "
        f"(var={h2['position_aware']['pca_explained_variance_ratio_sum']:.3f}): "
        f"macro-F1 = {h2['position_aware']['macro_f1']:.4f}")
    add(f"- Hybrid (DSGE + PCA-position): macro-F1 = {h2['hybrid']['macro_f1']:.4f}")
    bs = h2["h4"]["bootstrap"]
    add(f"`bootstrap_compare`: Δ = {bs['delta']:+.4f}, p = {_fmt_p(bs['p_value'])}, "
        f"CI = [{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}].")
    add(f"**Verdict (H4):** {h2['h4']['verdict']}")
    add("")
    add(f"- Baseline (fixed-stat + PCA-position): macro-F1 = "
        f"{h2['h4_strict']['baseline_macro_f1']:.4f}")
    add(f"- Full hybrid (DSGE + fixed-stat + PCA-position): macro-F1 = "
        f"{h2['h4_strict']['full_macro_f1']:.4f}")
    bs = h2["h4_strict"]["bootstrap"]
    add(f"`bootstrap_compare`: Δ = {bs['delta']:+.4f}, p = {_fmt_p(bs['p_value'])}, "
        f"CI = [{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}].")
    add(f"**Verdict (H4★):** {h2['h4_strict']['verdict']}")
    add("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))


# ============================ Driver =============================== #

def main():
    base = Path(__file__).resolve().parent.parent
    results = base / "results" / "real"
    results.mkdir(parents=True, exist_ok=True)

    print(">>> Building real-data dataset (2G band)…", flush=True)
    ds = build_real_dataset(
        n_windows_per_file=200,
        win_samples=4096,
        n_fft=256, hop=128,
        n_time_blocks=20,
        energy_std_thresh=0.8,
        max_frames_per_class=5000,
        seed=2026,
    )
    print(f"profiles={ds['profiles'].shape} classes={ds['n_classes']} "
          f"groups={len(np.unique(ds['groups']))}", flush=True)
    # Persist a compact data summary (without the big profile matrix).
    (results / "dataset_summary.json").write_text(json.dumps(dict(
        n_classes=ds["n_classes"], class_names=ds["class_names"],
        per_class_kept=ds["per_class_kept"], meta=ds["meta"],
        fs=ds["fs"], n_fft=ds["n_fft"], hop=ds["hop"],
        win_samples=ds["win_samples"], n_time_blocks=ds["n_time_blocks"],
        energy_std_thresh=ds["energy_std_thresh"], seed=ds["seed"],
        n_frames=int(ds["profiles"].shape[0]),
    ), indent=2))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        print("\n>>> H1 gate (group-level)", flush=True)
        h1 = run_h1_real(ds["profiles"], ds["y"], ds["groups"])
        (results / "h1_gate.json").write_text(json.dumps(h1, indent=2))
        print(f"H1 verdict: {'PASS' if h1['passed'] else 'FAIL'} "
              f"best={h1['best_moment']} p_kw={_fmt_p(h1['best_p_value'])}")

        print("\n>>> H2 + H4 + H4★ (basis grid + PATP)", flush=True)
        h2 = run_h2_real(ds["profiles"], ds["y"], ds["groups"], ds["n_classes"])
        # Strip the heavy split index lists for the on-disk JSON.
        h2_to_save = {k: v for k, v in h2.items() if k != "_split_keys"}
        (results / "h2.json").write_text(json.dumps(h2_to_save, indent=2))
        print(f"H2 verdict: {h2['h2']['verdict']} "
              f"(DSGE {h2['h2']['dsge_macro_f1']:.4f} vs stat "
              f"{h2['h2']['stat_macro_f1']:.4f})")
        print(f"H4 verdict: {h2['h4']['verdict']} | "
              f"H4★ verdict: {h2['h4_strict']['verdict']}")

        print("\n>>> H3 CFO sweep (controlled CFO on fresh test-side windows)", flush=True)
        h3 = run_h3_real(ds, h2)
        (results / "h3_cfo.json").write_text(json.dumps(h3, indent=2))
        print(f"H3 verdict: {h3['h3']['verdict']} "
              f"(DSGE retention={h3['retention']['dsge']:.3f})")

        write_report(ds, h1, h2, h3, results / "verification_report.md")
        print(f"\nReport: {results / 'verification_report.md'}")


if __name__ == "__main__":
    raise SystemExit(main())
