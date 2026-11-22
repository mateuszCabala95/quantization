"""Shared loading and derivation logic for the compression benchmark.

Used by both ``compression_benchmark.ipynb`` and ``verify_metrics.py`` so the
notebook's figures and the verification checks are computed from one set of
definitions. Formulas mirror the Rust crate (``trainer/src/pruning.rs`` and
``trainer/src/quantization/``).

Sections:

* constants: paths, architecture of ``TeacherCNN``, experiment model names,
* typed records of ``pruning_results.json`` / ``quantization_results.json``,
* :class:`QuantVariant`: everything encoded in a quantized model's name,
* loaders: results, data frames, weight distributions, ``.mpk`` checkpoints,
* reference math: symmetric quantization, bit unpacking, CSR size, entropy.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, TypedDict, cast

import msgpack
import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float32]
IntArray = npt.NDArray[np.int16]
Calibration = Literal["minmax", "absmean"]

# --- Paths --------------------------------------------------------------------

ROOT: Final = Path(__file__).resolve().parent.parent
METRICS_DIR: Final = ROOT / "artifacts" / "metrics"
CHECKPOINTS_DIR: Final = ROOT / "artifacts" / "checkpoints"
FIGURES_DIR: Final = ROOT / "artifacts" / "figures"

# --- TeacherCNN ---------------------------------------------------------------

LAYERS: Final = ["conv1", "conv2", "linear1", "linear2"]
# Burn layouts: Conv2d weight [out, in, kh, kw]; Linear weight [d_in, d_out].
WEIGHT_SHAPES: Final[dict[str, tuple[int, ...]]] = {
    "conv1": (64, 1, 2, 2),
    "conv2": (128, 64, 2, 2),
    "linear1": (6 * 6 * 128, 512),
    "linear2": (512, 10),
}
BIAS_SIZES: Final = {"conv1": 64, "conv2": 128, "linear1": 512, "linear2": 10}
# Output-channel axis used for per-channel scales (Conv2d axis 0, Linear axis 1).
CHANNEL_AXIS: Final = {"conv1": 0, "conv2": 0, "linear1": 1, "linear2": 1}
# Row counts used by the Rust CSR estimate (theoretical_csr_bytes).
CSR_ROWS: Final = {"conv1": 64, "conv2": 128, "linear1": 512, "linear2": 10}

WEIGHT_COUNTS: Final = {k: int(np.prod(s)) for k, s in WEIGHT_SHAPES.items()}
TOTAL_WEIGHTS: Final = sum(WEIGHT_COUNTS.values())
TOTAL_PARAMS: Final = TOTAL_WEIGHTS + sum(BIAS_SIZES.values())  # 2 398 154

# --- Experiments --------------------------------------------------------------

BASELINE_ACCURACY: Final = 0.8644
# The quantization runner measures its own baseline in the same process (same GPU
# state) but quantization_results.json stores only the quantized variants; this
# value is the baseline_fp32 row printed by `quantize_experiment` (Stage 2 console).
STAGE2_BASELINE_LATENCY_MS: Final = 797.940
# zstd level of `zstd_compressed_bytes` (ZSTD_LEVEL in trainer/src/constants.rs).
ZSTD_LEVEL: Final = 3

MB: Final = 1e6  # decimal megabytes, so 9 593 384 B reads as 9.59 MB

# Layers whose raw weights are exported to the *_weight_distributions.json files.
DISTRIBUTION_LAYERS: Final = ["conv1", "linear1"]

PRUNING_MODELS: Final = ["baseline_fp32", "pruned_50", "pruned_75", "pruned_85", "pruned_90", "pruned_95"]
QUANT_MODELS: Final = [f"quant_int{b}_{g}" for b in (8, 4, 2) for g in ("per_tensor", "per_channel")] + [
    "quant_int2_absmean_per_tensor", "quant_int2_absmean_per_channel"]
# Largest magnitude of the symmetric integer range, per bit width.
Q_MAX_BY_BITS: Final = {8: 127, 4: 7, 2: 1}


# --- Result records -----------------------------------------------------------


class PruningResult(TypedDict):
    """One row of ``pruning_results.json`` (``PruningResult`` in prune_experiment.rs)."""

    model_name: str
    target_sparsity: float
    actual_global_sparsity: float
    layer_sparsity: dict[str, float]
    oneshot_accuracy: float
    oneshot_loss: float
    finetuned_accuracy: float
    finetuned_loss: float
    inference_latency_ms: float
    dense_mpk_bytes: int
    zstd_compressed_bytes: int
    theoretical_csr_bytes: int


class QuantizationResult(TypedDict):
    """One row of ``quantization_results.json`` (``QuantizationResult`` in quantization/report.rs)."""

    model_name: str
    quant_scheme: str
    accuracy: float
    loss: float
    accuracy_delta_vs_baseline: float
    inference_latency_ms: float
    dense_mpk_bytes: int
    zstd_compressed_bytes: int
    theoretical_bytes: int
    per_layer_quantization_mse: dict[str, float]
    per_layer_quantization_sse: dict[str, float]


PRUNING_KEYS: Final = frozenset(PruningResult.__required_keys__)
QUANT_KEYS: Final = frozenset(QuantizationResult.__required_keys__)


# --- Quantization variants ----------------------------------------------------


@dataclass(frozen=True)
class QuantVariant:
    """Quantization configuration encoded in a model name.

    ``quant_int4_per_channel`` -> 4 bits, MinMax, per-channel;
    ``quant_int2_absmean_per_tensor`` -> 2 bits, AbsMean, per-tensor.
    """

    name: str
    bits: int
    q_max: int
    per_channel: bool
    calibration: Calibration

    @classmethod
    def parse(cls, model_name: str) -> QuantVariant:
        bits = int(model_name.split("_")[1].removeprefix("int"))
        return cls(
            name=model_name,
            bits=bits,
            q_max=Q_MAX_BY_BITS[bits],
            per_channel=model_name.endswith("per_channel"),
            calibration="absmean" if "_absmean_" in model_name else "minmax",
        )

    @property
    def levels(self) -> int:
        """Number of representable integers (255, 15 or 3)."""
        return 2 * self.q_max + 1

    @property
    def label(self) -> str:
        """Short human label, e.g. ``INT2 AbsMean per-channel``."""
        calib = "AbsMean" if self.calibration == "absmean" else "MinMax"
        return f"INT{self.bits} {calib} {'per-channel' if self.per_channel else 'per-tensor'}"

    @property
    def is_bit_packed(self) -> bool:
        """Whether the checkpoint is the bit-packed MessagePack format.

        ``quant_int8_per_tensor`` is the exception: it is a Burn record with
        natively quantized tensors.
        """
        return self.name != "quant_int8_per_tensor"

    @property
    def checkpoint_path(self) -> Path:
        """E.g. ``artifacts/checkpoints/quantized_int4_per_channel.mpk``."""
        return CHECKPOINTS_DIR / (self.name.replace("quant_", "quantized_", 1) + ".mpk")

    def scale_count(self, layer: str) -> int:
        """Number of scales stored for ``layer``: one, or one per output channel."""
        return WEIGHT_SHAPES[layer][CHANNEL_AXIS[layer]] if self.per_channel else 1

    def theoretical_bytes(self) -> int:
        """Packed weights + F32 scales + FP32 biases (``theoretical_bytes`` in Rust)."""
        return sum(
            packed_len(WEIGHT_COUNTS[layer], self.bits) + 4 * self.scale_count(layer) + 4 * BIAS_SIZES[layer]
            for layer in LAYERS
        )


QUANT_VARIANTS: Final = {name: QuantVariant.parse(name) for name in QUANT_MODELS}
# Variants stored as bit-packed MessagePack checkpoints.
PACKED_MODELS: Final = [name for name, variant in QUANT_VARIANTS.items() if variant.is_bit_packed]
# Per-tensor variants, whose raw values are in quantization_weight_distributions.json.
DISTRIBUTION_MODELS: Final = ["quant_int8_per_tensor", "quant_int4_per_tensor", "quant_int2_per_tensor",
                              "quant_int2_absmean_per_tensor"]


# --- Results and data frames --------------------------------------------------


def load_json(name: str) -> Any:
    return json.loads((METRICS_DIR / name).read_text(encoding="utf-8"))


def load_results() -> tuple[list[PruningResult], list[QuantizationResult]]:
    """Rows of both result files, as stored (schema is checked by verify_metrics.py)."""
    pruning = cast("list[PruningResult]", load_json("pruning_results.json"))
    quant = cast("list[QuantizationResult]", load_json("quantization_results.json"))
    return pruning, quant


def pruning_frame(pruning: Iterable[PruningResult]) -> pd.DataFrame:
    """One row per pruned model with ``sparsity_<layer>`` and ``relative_latency`` columns."""
    rows: list[dict[str, Any]] = []
    for r in pruning:
        row: dict[str, Any] = {k: v for k, v in r.items() if k != "layer_sparsity"}
        # Column order is fixed here; the key order of the JSON object is not.
        row.update({f"sparsity_{layer}": r["layer_sparsity"][layer] for layer in LAYERS})
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("target_sparsity").reset_index(drop=True)
    baseline_latency = df.loc[df.model_name == "baseline_fp32", "inference_latency_ms"].item()
    df["relative_latency"] = df["inference_latency_ms"] / baseline_latency
    return df


def quantization_frame(quant: Iterable[QuantizationResult]) -> pd.DataFrame:
    """One row per quantized model with ``mse_<layer>`` and ``relative_latency`` columns."""
    rows: list[dict[str, Any]] = []
    for r in quant:
        row: dict[str, Any] = {k: v for k, v in r.items() if not k.startswith("per_layer")}
        row.update({f"mse_{k}": v for k, v in r["per_layer_quantization_mse"].items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    df["relative_latency"] = df["inference_latency_ms"] / STAGE2_BASELINE_LATENCY_MS
    return df


def summary_frame(prune_df: pd.DataFrame, quant_df: pd.DataFrame,
                  pruned: Sequence[str] = ("pruned_85", "pruned_90"),
                  quant_models: Sequence[str] | None = None) -> pd.DataFrame:
    """One row per method; ``quant_models=None`` includes every quantization variant."""
    if quant_models is None:
        quant_models = list(quant_df.model_name)
    base = prune_df[prune_df.model_name == "baseline_fp32"].iloc[0]
    base_dense = base.dense_mpk_bytes
    rows: list[dict[str, Any]] = [{
        "Metoda": "baseline_fp32",
        "Rodzina": "Baseline",
        "Bity/wagę": 32,
        "Dotrenowanie": "-",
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
            "Bity/wagę": 32,
            "Dotrenowanie": "4 epoki FT",
            "Accuracy [%]": r.finetuned_accuracy * 100,
            "Δ Accuracy [pp]": (r.finetuned_accuracy - BASELINE_ACCURACY) * 100,
            "Checkpoint .mpk [MB]": r.dense_mpk_bytes / MB,
            "Teoretyczny [MB]": r.theoretical_csr_bytes / MB,
            "Format teoretyczny": "CSR (val f32 + col u32)",
            "zstd [MB]": r.zstd_compressed_bytes / MB,
            "Kompresja zstd [×]": base_dense / r.zstd_compressed_bytes,
            "Latencja [× baseline]": r.relative_latency,
        })
    for name in quant_models:
        r = quant_df[quant_df.model_name == name].iloc[0]
        bits = QuantVariant.parse(r.model_name).bits
        rows.append({
            "Metoda": r.model_name,
            "Rodzina": "Kwantyzacja",
            "Bity/wagę": bits,
            "Dotrenowanie": "brak (PTQ)",
            "Accuracy [%]": r.accuracy * 100,
            "Δ Accuracy [pp]": r.accuracy_delta_vs_baseline * 100,
            "Checkpoint .mpk [MB]": r.dense_mpk_bytes / MB,
            "Teoretyczny [MB]": r.theoretical_bytes / MB,
            "Format teoretyczny": f"int{bits} + skale/bias F32",
            "zstd [MB]": r.zstd_compressed_bytes / MB,
            "Kompresja zstd [×]": base_dense / r.zstd_compressed_bytes,
            "Latencja [× baseline]": r.relative_latency,
        })
    return pd.DataFrame(rows)


# --- Weight distributions -----------------------------------------------------


@dataclass(frozen=True)
class QuantDistribution:
    """Exported values of one per-tensor variant, keyed by layer name."""

    bits: int
    q_max: int
    dequant: dict[str, FloatArray]
    ints: dict[str, IntArray]
    scale: dict[str, float]


@dataclass(frozen=True)
class WeightDistributions:
    """Raw weights of :data:`DISTRIBUTION_LAYERS` before and after compression."""

    baseline_fp32: dict[str, FloatArray]
    pruned_85_oneshot: dict[str, FloatArray]
    pruned_85_finetuned: dict[str, FloatArray]
    quant: dict[str, QuantDistribution]

    @property
    def int8(self) -> QuantDistribution:
        """The int8 per-tensor variant."""
        return self.quant["quant_int8_per_tensor"]


def _float_arrays(values: dict[str, list[float]]) -> dict[str, FloatArray]:
    return {layer: np.asarray(v, dtype=np.float32) for layer, v in values.items()}


def load_weight_distributions() -> WeightDistributions:
    """Weight vectors as float32/int16 arrays (the raw JSON lists are dropped)."""
    pruning = load_json("pruning_weight_distributions.json")
    baseline, oneshot, finetuned = (
        _float_arrays(pruning[key]) for key in ("baseline_fp32", "pruned_85_oneshot", "pruned_85_finetuned")
    )
    del pruning

    raw = load_json("quantization_weight_distributions.json")
    quant = {
        variant: QuantDistribution(
            bits=int(d["bits"]),
            q_max=int(d["q_max"]),
            dequant=_float_arrays(d["dequantized_fp32"]),
            ints={layer: np.asarray(v, dtype=np.int16) for layer, v in d["int_values"].items()},
            scale={layer: float(v) for layer, v in d["scale"].items()},
        )
        for variant, d in raw.items()
    }
    del raw
    return WeightDistributions(baseline, oneshot, finetuned, quant)


# --- Symmetric quantization ---------------------------------------------------


def round_half_away(x: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.floating[Any]]:
    """Rust ``f32::round`` semantics (ties away from zero), unlike ``np.rint``."""
    return np.sign(x) * np.floor(np.abs(x) + np.float32(0.5))


def quantize_symmetric(weights: npt.ArrayLike, layer: str, variant: QuantVariant) -> tuple[IntArray, FloatArray]:
    """Symmetric quantization mirroring ``quantize_symmetric`` in Rust.

    Scale per tensor or per output channel: ``max|W| / q_max`` (``"minmax"``) or
    ``mean(|W|)`` (``"absmean"``, accumulated in float64 like Rust); then
    ``q = clamp(round(W/s), -q_max, q_max)``. Returns flat integers and the scales.
    """
    q_max = variant.q_max
    w = np.asarray(weights).reshape(WEIGHT_SHAPES[layer]).astype(np.float32)
    reduce_axes: tuple[int, ...] | None = None
    if variant.per_channel:
        reduce_axes = tuple(a for a in range(w.ndim) if a != CHANNEL_AXIS[layer])
    abs_w = np.abs(w)
    scales: FloatArray
    if variant.calibration == "minmax":
        # float32 / float32 stays float32 (as in Rust); the cast only informs the type checker.
        scales = (abs_w.max(axis=reduce_axes, keepdims=True) / np.float32(q_max)).astype(np.float32, copy=False)
    elif variant.calibration == "absmean":
        scales = abs_w.astype(np.float64).mean(axis=reduce_axes, keepdims=True).astype(np.float32)
    else:
        raise ValueError(f"unknown calibration {variant.calibration!r}")
    safe = np.where(scales == 0, np.float32(1), scales)
    clipped = np.clip(round_half_away(w / safe), -q_max, q_max)
    ints: IntArray = np.where(scales == 0, 0, clipped).astype(np.int16)
    return ints.reshape(-1), scales.reshape(-1)


def dequantize_symmetric(ints: IntArray, scales: FloatArray, layer: str) -> FloatArray:
    """``q * scale`` with one scale per tensor or per output channel of ``layer``."""
    shape = WEIGHT_SHAPES[layer]
    if scales.size == 1:
        return (ints.astype(np.float32) * scales[0]).reshape(-1)
    axis = CHANNEL_AXIS[layer]
    bshape = [1] * len(shape)
    bshape[axis] = shape[axis]
    return (ints.reshape(shape).astype(np.float32) * scales.reshape(bshape)).reshape(-1)


# --- Bit-packed checkpoints ---------------------------------------------------


def packed_len(count: int, bits: int) -> int:
    """Bytes needed for ``count`` values of ``bits`` bits: ``ceil(count * bits / 8)``."""
    return (count * bits + 7) // 8


def unpack_codes(packed: bytes, bits: int, q_max: int, count: int) -> IntArray:
    """Decode values written by ``pack_values`` in trainer/src/quantization/bitpack.rs.

    INT8 is one two's-complement byte per value. INT4 / INT2 store the
    non-negative code ``q + q_max`` in 4 / 2 bits, first value in the lowest bits.
    """
    raw = np.frombuffer(packed, dtype=np.uint8)
    if bits == 8:
        return raw.view(np.int8)[:count].astype(np.int16)
    per_byte = 8 // bits
    shifts = np.arange(per_byte, dtype=np.uint8) * bits
    codes = (raw[:, None] >> shifts) & ((1 << bits) - 1)
    return codes.reshape(-1)[:count].astype(np.int16) - q_max


@dataclass(frozen=True)
class QuantLayer:
    """One layer of a bit-packed checkpoint (``QuantLayer`` in quantization/checkpoint.rs)."""

    name: str
    shape: tuple[int, ...]
    channel_axis: int | None
    scales: FloatArray
    num_values: int
    packed_values: bytes
    bias: FloatArray


@dataclass(frozen=True)
class QuantCheckpoint:
    """Decoded ``quantized_*.mpk`` file (``QuantCheckpoint`` in quantization/checkpoint.rs)."""

    scheme: str
    bits: int
    q_max: int
    calibration: str
    storage: str
    layers: list[QuantLayer]


def load_quant_checkpoint(path: Path) -> QuantCheckpoint:
    """Decode a bit-packed MessagePack checkpoint written by ``quantize_experiment``."""
    raw = msgpack.unpackb(path.read_bytes(), raw=False)
    layers = [
        QuantLayer(
            name=layer["name"],
            shape=tuple(layer["shape"]),
            channel_axis=layer["channel_axis"],
            scales=np.asarray(layer["scales"], dtype=np.float32),
            num_values=int(layer["num_values"]),
            packed_values=bytes(layer["packed_values"]),
            bias=np.asarray(layer["bias"], dtype=np.float32),
        )
        for layer in raw["layers"]
    ]
    return QuantCheckpoint(
        scheme=raw["scheme"],
        bits=int(raw["bits"]),
        q_max=int(raw["q_max"]),
        calibration=raw["calibration"],
        storage=raw["storage"],
        layers=layers,
    )


# --- Size models and statistics -----------------------------------------------


def csr_index_overhead() -> int:
    """Bytes of CSR row pointers over all layers: ``(rows + 1) * 4`` each."""
    return sum((rows + 1) * 4 for rows in CSR_ROWS.values())


def csr_bytes(layer_sparsity: dict[str, float]) -> float:
    """Rust CSR estimate before rounding up: ``nnz * 8 + (rows + 1) * 4`` per layer."""
    return sum(WEIGHT_COUNTS[k] * (1 - layer_sparsity[k]) * 8 + (CSR_ROWS[k] + 1) * 4 for k in LAYERS)


def csr_bytes_curve(global_sparsity: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.floating[Any]]:
    """Exact Rust CSR estimate as a function of global sparsity.

    Sum over layers of ``nnz * 8 + (rows + 1) * 4``; total nnz depends only on the
    global sparsity, so the curve is linear in it.
    """
    return (1.0 - global_sparsity) * TOTAL_WEIGHTS * 8 + csr_index_overhead()


def csr_break_even(dense_bytes: float) -> float:
    """Global sparsity at which the CSR estimate equals the dense checkpoint size."""
    return 1.0 - (dense_bytes - csr_index_overhead()) / (TOTAL_WEIGHTS * 8)


def shannon_entropy_bits(values: npt.ArrayLike) -> float:
    """Order-0 entropy in bits per value."""
    _, counts = np.unique(values, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())
