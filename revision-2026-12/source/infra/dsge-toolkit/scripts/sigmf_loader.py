"""SigMF loader for SDR datasets.

SigMF (Signal Metadata Format) is the de-facto standard for sharing raw I/Q
recordings: ORACLE, AirID, OSU NetSTAR, ANDRO, POWDER, Det-RAN, and many
others use it.

A SigMF "recording" is a pair of files:
    <name>.sigmf-meta   — JSON metadata (datatype, sample rate, captures, annotations)
    <name>.sigmf-data   — raw binary samples in the datatype declared in meta

Datatypes supported by this loader (per SigMF v1.0):
    cf32_le  — complex64 little-endian (most common)
    ci16_le  — complex int16 little-endian (compact, used by USRP/HackRF)
    cf64_le  — complex128 little-endian (rare)
    rf32_le  — real float32
    ri16_le  — real int16

Usage:
    from sigmf_loader import load_sigmf, load_sigmf_with_annotations

    samples, meta = load_sigmf('path/to/recording')
    # samples: complex64 array (or float32 for real signals)
    # meta: dict from .sigmf-meta

    bursts, labels = load_sigmf_with_annotations('path/to/recording',
                                                  label_key='core:label')
    # bursts: list of arrays, one per annotation segment
    # labels: list of label strings
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


# Datatype string -> numpy dtype + complex flag
DTYPE_MAP = {
    "cf32_le": (np.dtype("<c8"), True),    # complex64
    "cf32":    (np.dtype("<c8"), True),
    "cf64_le": (np.dtype("<c16"), True),   # complex128
    "ci16_le": (np.dtype("<i2"), True),    # int16 — needs view
    "ci16":    (np.dtype("<i2"), True),
    "ci8_le":  (np.dtype("<i1"), True),    # int8
    "rf32_le": (np.dtype("<f4"), False),   # real float32
    "rf32":    (np.dtype("<f4"), False),
    "ri16_le": (np.dtype("<i2"), False),
    "ri16":    (np.dtype("<i2"), False),
}


def _resolve_paths(path: str | Path) -> tuple[Path, Path]:
    """Given a base path, .sigmf-meta, or .sigmf-data — return (meta, data)."""
    p = Path(path)
    if p.suffix == ".sigmf-meta":
        meta = p
        data = p.with_suffix(".sigmf-data")
    elif p.suffix == ".sigmf-data":
        data = p
        meta = p.with_suffix(".sigmf-meta")
    else:
        # Base path without extension
        meta = p.with_suffix(".sigmf-meta")
        data = p.with_suffix(".sigmf-data")

    if not meta.exists():
        raise FileNotFoundError(f"SigMF metadata not found: {meta}")
    if not data.exists():
        raise FileNotFoundError(f"SigMF data not found: {data}")
    return meta, data


def load_sigmf(path: str | Path,
               max_samples: int | None = None,
               offset_samples: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a SigMF recording.

    Parameters
    ----------
    path : path to .sigmf-meta, .sigmf-data, or base path without extension
    max_samples : optional — read at most this many samples (after offset)
    offset_samples : skip this many samples from the start

    Returns
    -------
    samples : np.ndarray
        Complex64 if recording is complex; float32 otherwise.
    meta : dict
        Parsed JSON metadata from .sigmf-meta.
    """
    meta_path, data_path = _resolve_paths(path)
    with open(meta_path) as f:
        meta = json.load(f)

    global_meta = meta.get("global", {})
    datatype_str = global_meta.get("core:datatype")
    if not datatype_str:
        raise ValueError(f"No core:datatype in {meta_path}")

    if datatype_str not in DTYPE_MAP:
        raise ValueError(f"Unsupported SigMF datatype: {datatype_str}. "
                         f"Supported: {sorted(DTYPE_MAP)}")
    base_dtype, is_complex = DTYPE_MAP[datatype_str]

    # For complex int types, samples are stored as interleaved I/Q ints,
    # so we read 2× the count and view-cast.
    if is_complex and base_dtype.kind in ("i", "u"):
        # Read interleaved I/Q ints; total array size = 2 * n_samples
        items_per_sample = 2
        item_size = base_dtype.itemsize
    elif is_complex:
        items_per_sample = 1  # complex dtype reads one item per sample
        item_size = base_dtype.itemsize
    else:
        items_per_sample = 1
        item_size = base_dtype.itemsize

    sample_size_bytes = items_per_sample * item_size
    file_size = data_path.stat().st_size
    total_samples = file_size // sample_size_bytes

    n_to_read = total_samples - offset_samples
    if max_samples is not None:
        n_to_read = min(n_to_read, max_samples)
    if n_to_read <= 0:
        raise ValueError(f"Nothing to read at offset {offset_samples}, "
                         f"total samples = {total_samples}")

    items_to_read = n_to_read * items_per_sample
    items_offset = offset_samples * items_per_sample

    samples = np.fromfile(data_path, dtype=base_dtype,
                          count=items_to_read, offset=items_offset * item_size)

    if is_complex and base_dtype.kind in ("i", "u"):
        # Reshape interleaved I/Q ints to complex64
        samples = samples.astype(np.float32).reshape(-1, 2)
        # Normalize int16 to ~[-1, 1] for downstream stability
        if base_dtype == np.dtype("<i2"):
            samples = samples / 32768.0
        elif base_dtype == np.dtype("<i1"):
            samples = samples / 128.0
        samples = samples[:, 0] + 1j * samples[:, 1]
        samples = samples.astype(np.complex64)
    elif is_complex:
        # Already complex
        samples = samples.astype(np.complex64)
    # else: real signal, leave as-is

    return samples, meta


def get_capture_segments(meta: dict[str, Any]) -> list[tuple[int, dict]]:
    """Return list of (start_sample, capture_dict) for each capture segment.

    SigMF captures define non-overlapping segments of the data, each with
    its own metadata (sample rate, frequency, time, etc.).
    """
    captures = meta.get("captures", [])
    return [(c.get("core:sample_start", 0), c) for c in captures]


def get_annotations(meta: dict[str, Any]) -> list[dict]:
    """Return list of annotation dicts. Each has core:sample_start, core:sample_count."""
    return meta.get("annotations", [])


def load_sigmf_with_annotations(
    path: str | Path,
    label_key: str | None = None,
    skip_unlabeled: bool = True,
) -> tuple[list[np.ndarray], list[Any]]:
    """Load a SigMF recording and split into per-annotation segments.

    Parameters
    ----------
    path : SigMF base path
    label_key : metadata key to extract as the label, e.g. 'core:label',
        'oracle:device_id', 'andro:protocol'. If None, returns all annotations
        without label extraction.
    skip_unlabeled : if True, drop segments that don't have label_key.

    Returns
    -------
    segments : list of np.ndarray, one per annotation
    labels : list of label values (str or int depending on metadata)

    This is the workhorse for transmitter fingerprinting datasets where each
    annotation tags a packet with its source transmitter ID.
    """
    samples, meta = load_sigmf(path)
    annotations = get_annotations(meta)

    segments: list[np.ndarray] = []
    labels: list[Any] = []
    for ann in annotations:
        start = ann.get("core:sample_start", 0)
        count = ann.get("core:sample_count")
        if count is None:
            continue
        segment = samples[start:start + count]
        if label_key is not None:
            if label_key not in ann:
                if skip_unlabeled:
                    continue
                labels.append(None)
            else:
                labels.append(ann[label_key])
        else:
            labels.append(ann)  # entire annotation dict
        segments.append(segment)

    return segments, labels


def discover_sigmf_files(directory: str | Path,
                         pattern: str = "*.sigmf-meta") -> list[Path]:
    """Recursively find SigMF recordings under a directory."""
    directory = Path(directory)
    return sorted(directory.rglob(pattern))


def summarize_sigmf(path: str | Path) -> dict:
    """Print a brief summary of a SigMF recording — useful for triage."""
    meta_path, data_path = _resolve_paths(path)
    with open(meta_path) as f:
        meta = json.load(f)
    g = meta.get("global", {})
    captures = meta.get("captures", [])
    annotations = meta.get("annotations", [])
    return {
        "file": str(meta_path),
        "datatype": g.get("core:datatype"),
        "sample_rate": g.get("core:sample_rate"),
        "frequency": (captures[0].get("core:frequency") if captures else None),
        "n_captures": len(captures),
        "n_annotations": len(annotations),
        "data_size_mb": data_path.stat().st_size / 1e6,
        "sigmf_version": g.get("core:version"),
        "author": g.get("core:author"),
    }


__all__ = [
    "load_sigmf",
    "load_sigmf_with_annotations",
    "get_capture_segments",
    "get_annotations",
    "discover_sigmf_files",
    "summarize_sigmf",
    "DTYPE_MAP",
]
