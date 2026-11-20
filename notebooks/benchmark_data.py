"""Shared loading and derivation logic for the compression benchmark.

Used by both ``compression_benchmark.ipynb`` and ``verify_metrics.py`` so the
notebook's figures and the verification checks are computed from one set of
definitions. Formulas mirror the Rust runners (``prune_experiment.rs``,
``quantize_experiment.rs``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = ROOT / "artifacts" / "metrics"
FIGURES_DIR = ROOT / "artifacts" / "figures"

LAYERS = ["conv1", "conv2", "linear1", "linear2"]
# Burn layouts: Conv2d weight [out, in, kh, kw]; Linear weight [d_in, d_out].
WEIGHT_SHAPES = {
    "conv1": (64, 1, 2, 2),
    "conv2": (128, 64, 2, 2),
    "linear1": (6 * 6 * 128, 512),
    "linear2": (512, 10),
}
BIAS_SIZES = {"conv1": 64, "conv2": 128, "linear1": 512, "linear2": 10}
# Output-channel axis used for per-channel scales (Conv2d axis 0, Linear axis 1).
CHANNEL_AXIS = {"conv1": 0, "conv2": 0, "linear1": 1, "linear2": 1}
# Row counts used by the Rust CSR estimate (theoretical_csr_bytes).
CSR_ROWS = {"conv1": 64, "conv2": 128, "linear1": 512, "linear2": 10}

WEIGHT_COUNTS = {k: int(np.prod(s)) for k, s in WEIGHT_SHAPES.items()}
TOTAL_WEIGHTS = sum(WEIGHT_COUNTS.values())
TOTAL_PARAMS = TOTAL_WEIGHTS + sum(BIAS_SIZES.values())  # 2 398 154

BASELINE_ACCURACY = 0.8644
# The quantization runner measures its own baseline in the same process (same GPU
# state) but quantization_results.json stores only the quantized variants; this
# value is the baseline_fp32 row printed by `quantize_experiment` (Stage 2 console).
STAGE2_BASELINE_LATENCY_MS = 735.270
Q_MAX = 127

MB = 1e6  # decimal megabytes, so 9 593 384 B reads as 9.59 MB


def load_json(name: str):
    return json.loads((METRICS_DIR / name).read_text(encoding="utf-8"))


def load_results() -> tuple[list[dict], list[dict]]:
    return load_json("pruning_results.json"), load_json("quantization_results.json")


def pruning_frame(pruning: list[dict]) -> pd.DataFrame:
    rows = []
    for r in pruning:
        row = {k: v for k, v in r.items() if k != "layer_sparsity"}
        row.update({f"sparsity_{k}": v for k, v in r["layer_sparsity"].items()})
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("target_sparsity").reset_index(drop=True)
    baseline_latency = df.loc[df.model_name == "baseline_fp32", "inference_latency_ms"].item()
    df["relative_latency"] = df["inference_latency_ms"] / baseline_latency
    return df


def quantization_frame(quant: list[dict]) -> pd.DataFrame:
    rows = []
    for r in quant:
        row = {k: v for k, v in r.items() if not k.startswith("per_layer")}
        row.update({f"mse_{k}": v for k, v in r["per_layer_quantization_mse"].items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    df["relative_latency"] = df["inference_latency_ms"] / STAGE2_BASELINE_LATENCY_MS
    return df


def csr_bytes_curve(global_sparsity: np.ndarray) -> np.ndarray:
    """Exact Rust CSR estimate as a function of global sparsity.

    Sum over layers of ``nnz * 8 + (rows + 1) * 4``; total nnz depends only on the
    global sparsity, so the curve is linear in it.
    """
    index_overhead = sum((rows + 1) * 4 for rows in CSR_ROWS.values())
    return (1.0 - global_sparsity) * TOTAL_WEIGHTS * 8 + index_overhead


def csr_break_even(dense_bytes: float) -> float:
    """Global sparsity at which the CSR estimate equals the dense checkpoint size."""
    index_overhead = sum((rows + 1) * 4 for rows in CSR_ROWS.values())
    return 1.0 - (dense_bytes - index_overhead) / (TOTAL_WEIGHTS * 8)


def summary_frame(prune_df: pd.DataFrame, quant_df: pd.DataFrame,
                  pruned=("pruned_85", "pruned_90")) -> pd.DataFrame:
    base = prune_df[prune_df.model_name == "baseline_fp32"].iloc[0]
    base_dense = base.dense_mpk_bytes
    rows = [{
        "Metoda": "baseline_fp32",
        "Rodzina": "Baseline",
        "Accuracy [%]": base.finetuned_accuracy * 100,
        "Δ Accuracy [pp]": 0.0,
        "Checkpoint .mpk [MB]": base.dense_mpk_bytes / MB,
        "Teoretyczny [MB]": TOTAL_PARAMS * 4 / MB,
        "Format teoretyczny": "FP32 (4 B/param)",
        "zstd [MB]": base.zstd_compressed_bytes / MB,
        "Kompresja zstd [×]": base_dense / base.zstd_compressed_bytes,
        "Latencja [× baseline]": 1.0,
    }]
    for name in pruned:
        r = prune_df[prune_df.model_name == name].iloc[0]
        rows.append({
            "Metoda": f"{name} (+FT)",
            "Rodzina": "Pruning",
            "Accuracy [%]": r.finetuned_accuracy * 100,
            "Δ Accuracy [pp]": (r.finetuned_accuracy - BASELINE_ACCURACY) * 100,
            "Checkpoint .mpk [MB]": r.dense_mpk_bytes / MB,
            "Teoretyczny [MB]": r.theoretical_csr_bytes / MB,
            "Format teoretyczny": "CSR (val f32 + col u32)",
            "zstd [MB]": r.zstd_compressed_bytes / MB,
            "Kompresja zstd [×]": base_dense / r.zstd_compressed_bytes,
            "Latencja [× baseline]": r.relative_latency,
        })
    for _, r in quant_df.iterrows():
        rows.append({
            "Metoda": r.model_name,
            "Rodzina": "Kwantyzacja",
            "Accuracy [%]": r.accuracy * 100,
            "Δ Accuracy [pp]": r.accuracy_delta_vs_baseline * 100,
            "Checkpoint .mpk [MB]": r.dense_mpk_bytes / MB,
            "Teoretyczny [MB]": r.theoretical_int8_bytes / MB,
            "Format teoretyczny": "int8 + skale/bias F32",
            "zstd [MB]": r.zstd_compressed_bytes / MB,
            "Kompresja zstd [×]": base_dense / r.zstd_compressed_bytes,
            "Latencja [× baseline]": r.relative_latency,
        })
    return pd.DataFrame(rows)


def load_weight_distributions() -> dict:
    """Weight vectors as float32/int arrays (the raw JSON lists are dropped)."""
    pruning = load_json("pruning_weight_distributions.json")
    out = {
        "baseline_fp32": {k: np.asarray(v, dtype=np.float32) for k, v in pruning["baseline_fp32"].items()},
        "pruned_85_oneshot": {k: np.asarray(v, dtype=np.float32) for k, v in pruning["pruned_85_oneshot"].items()},
        "pruned_85_finetuned": {k: np.asarray(v, dtype=np.float32) for k, v in pruning["pruned_85_finetuned"].items()},
    }
    del pruning
    quant = load_json("quantization_weight_distributions.json")["quant_int8_per_tensor"]
    out["quant_dequant"] = {k: np.asarray(v, dtype=np.float32) for k, v in quant["dequantized_fp32"].items()}
    out["quant_int8"] = {k: np.asarray(v, dtype=np.int16) for k, v in quant["int8_values"].items()}
    out["quant_scale"] = {k: float(v) for k, v in quant["scale"].items()}
    del quant
    return out


def per_channel_int8(weights: np.ndarray, layer: str) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel int8, mirroring ``quantize_int8`` in Rust."""
    w = weights.reshape(WEIGHT_SHAPES[layer]).astype(np.float32)
    axis = CHANNEL_AXIS[layer]
    reduce_axes = tuple(a for a in range(w.ndim) if a != axis)
    scales = np.abs(w).max(axis=reduce_axes, keepdims=True) / np.float32(Q_MAX)
    safe = np.where(scales == 0, np.float32(1), scales)
    ints = np.clip(np.rint(w / safe), -Q_MAX, Q_MAX)
    ints = np.where(scales == 0, 0, ints).astype(np.int16)
    return ints.reshape(-1), scales.reshape(-1)


def dequantize_per_channel(ints: np.ndarray, scales: np.ndarray, layer: str) -> np.ndarray:
    shape = WEIGHT_SHAPES[layer]
    axis = CHANNEL_AXIS[layer]
    bshape = [1] * len(shape)
    bshape[axis] = shape[axis]
    return (ints.reshape(shape).astype(np.float32) * scales.reshape(bshape)).reshape(-1)


def shannon_entropy_bits(values: np.ndarray) -> float:
    """Order-0 entropy in bits per value."""
    _, counts = np.unique(values, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())
