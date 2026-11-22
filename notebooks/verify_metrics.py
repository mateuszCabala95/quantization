"""Consistency checks for Stage 1 (pruning) and Stage 2 (int8/int4/int2 PTQ) artifacts.

Independently recomputes the derived quantities stored in artifacts/metrics/
(theoretical sizes, layer sparsity, quantization MSE, integer reconstruction)
from the exported weights and the documented formulas, and decodes the
bit-packed int8/int4/int2 checkpoints. Exits with status 1 if any check fails.

    .venv/Scripts/python notebooks/verify_metrics.py

All loading, decoding and reference math comes from ``benchmark_data``; this
module only states what must hold.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field

import numpy as np

import benchmark_data as bd


@dataclass
class Checks:
    """Collected check results: ``(passed, name, detail)`` in execution order."""

    results: list[tuple[bool, str, str]] = field(default_factory=list)

    def check(self, ok: bool | np.bool_, name: str, detail: str = "") -> None:
        self.results.append((bool(ok), name, detail))

    @property
    def failed(self) -> int:
        return sum(not ok for ok, _, _ in self.results)

    def report(self) -> None:
        width = max(len(name) for _, name, _ in self.results)
        for ok, name, detail in self.results:
            print(f"[{'PASS' if ok else 'FAIL'}] {name:<{width}}  {detail}")
        print(f"\n{len(self.results) - self.failed}/{len(self.results)} checks passed")


def rel_close(a: float, b: float, rel: float) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=0.0)


def mse(reference: np.ndarray, reconstructed: np.ndarray) -> float:
    """Mean squared error in float64, like ``error_stats`` in Rust."""
    return float(np.mean((reference.astype(np.float64) - reconstructed.astype(np.float64)) ** 2))


def check_schema(c: Checks, pruning: list[bd.PruningResult], quant: list[bd.QuantizationResult]) -> None:
    pruning_names = sorted(r["model_name"] for r in pruning)
    quant_names = sorted(r["model_name"] for r in quant)
    c.check(pruning_names == sorted(bd.PRUNING_MODELS), "pruning: model set", f"{pruning_names}")
    c.check(quant_names == sorted(bd.QUANT_MODELS), "quantization: model set", f"{quant_names}")
    for p in pruning:
        missing = bd.PRUNING_KEYS - p.keys()
        c.check(not missing, f"pruning: keys {p['model_name']}", f"missing={sorted(missing)}")
        c.check(set(p["layer_sparsity"]) == set(bd.LAYERS), f"pruning: layers {p['model_name']}")
    for q in quant:
        missing = bd.QUANT_KEYS - q.keys()
        c.check(not missing, f"quantization: keys {q['model_name']}", f"missing={sorted(missing)}")
        c.check(set(q["per_layer_quantization_mse"]) == set(bd.LAYERS), f"quantization: layers {q['model_name']}")


def check_architecture(c: Checks, base: bd.PruningResult) -> None:
    c.check(bd.TOTAL_PARAMS == 2_398_154, "architecture: parameter count", f"{bd.TOTAL_PARAMS:,}")
    c.check(base["finetuned_accuracy"] == bd.BASELINE_ACCURACY, "baseline accuracy = 0.8644",
            f"{base['finetuned_accuracy']}")
    overhead = base["dense_mpk_bytes"] - bd.TOTAL_PARAMS * 4
    c.check(0 <= overhead < 4096, "baseline .mpk = 4 B/param + small header", f"header={overhead} B")


def check_pruning(c: Checks, pruning: list[bd.PruningResult], base: bd.PruningResult) -> None:
    for r in pruning:
        name, ls = r["model_name"], r["layer_sparsity"]
        weighted = sum(ls[k] * bd.WEIGHT_COUNTS[k] for k in bd.LAYERS) / bd.TOTAL_WEIGHTS
        c.check(abs(weighted - r["actual_global_sparsity"]) < 1e-6,
                f"pruning: layer sparsity sums to global ({name})",
                f"{weighted:.7f} vs {r['actual_global_sparsity']:.7f}")
        csr = math.ceil(bd.csr_bytes(ls))
        c.check(abs(csr - r["theoretical_csr_bytes"]) <= 2, f"pruning: theoretical_csr_bytes ({name})",
                f"{csr} vs {r['theoretical_csr_bytes']}")
        c.check(r["dense_mpk_bytes"] == base["dense_mpk_bytes"], f"pruning: dense size unchanged ({name})")
    breakeven = bd.csr_break_even(base["dense_mpk_bytes"])
    c.check(abs(breakeven - 0.5) < 1e-3, "pruning: CSR break-even at ~50% sparsity", f"{breakeven:.5f}")


def check_quantization_metrics(c: Checks, quant: list[bd.QuantizationResult]) -> None:
    for r in quant:
        name = r["model_name"]
        c.check(abs(r["accuracy_delta_vs_baseline"] - (r["accuracy"] - bd.BASELINE_ACCURACY)) < 1e-9,
                f"quantization: accuracy delta ({name})")
        expected = bd.QuantVariant.parse(name).theoretical_bytes()
        c.check(expected == r["theoretical_bytes"], f"quantization: theoretical_bytes ({name})",
                f"{expected} vs {r['theoretical_bytes']}")
        for k in bd.LAYERS:
            stored_mse, stored_sse = r["per_layer_quantization_mse"][k], r["per_layer_quantization_sse"][k]
            c.check(rel_close(stored_mse * bd.WEIGHT_COUNTS[k], stored_sse, 1e-9),
                    f"quantization: SSE = MSE*N ({name}/{k})")


def check_weights(c: Checks, w: bd.WeightDistributions, by_p: dict[str, bd.PruningResult],
                  by_q: dict[str, bd.QuantizationResult]) -> None:
    for k in bd.DISTRIBUTION_LAYERS:
        baseline = w.baseline_fp32[k]
        ref = baseline.astype(np.float64)
        c.check(ref.size == bd.WEIGHT_COUNTS[k], f"weights: baseline {k} size", f"{ref.size}")

        # int8 per-tensor: values read back from the (partly natively quantized) model.
        ints, deq, scale = w.int8.ints[k], w.int8.dequant[k].astype(np.float64), w.int8.scale[k]
        c.check(ints.min() >= -127 and ints.max() <= 127, f"per-tensor: {k} ints in [-127, 127]",
                f"[{ints.min()}, {ints.max()}]")
        err = np.abs(ints * scale - deq).max()
        c.check(err <= 1e-3 * scale, f"per-tensor: {k} dequant = int8 * scale", f"max err {err:.2e}")
        c.check(rel_close(scale, np.abs(ref).max() / 127, 1e-6), f"per-tensor: {k} scale = max|W|/127",
                f"{scale:.8g}")
        recomputed = mse(ref, deq)
        stored = by_q["quant_int8_per_tensor"]["per_layer_quantization_mse"][k]
        c.check(rel_close(recomputed, stored, 1e-3), f"per-tensor: {k} MSE recomputed",
                f"{recomputed:.4e} vs {stored:.4e}")

        # Every fake-quantized variant: recompute integers from the baseline weights.
        for name in bd.PACKED_MODELS:
            q, s = bd.quantize_symmetric(baseline, k, bd.QUANT_VARIANTS[name])
            recomputed = mse(ref, bd.dequantize_symmetric(q, s, k))
            stored = by_q[name]["per_layer_quantization_mse"][k]
            c.check(rel_close(recomputed, stored, 1e-3), f"{name}: {k} MSE recomputed",
                    f"{recomputed:.4e} vs {stored:.4e}")

        # Exported per-tensor distributions for int4 / int2 (MinMax and AbsMean).
        for name in bd.DISTRIBUTION_MODELS[1:]:
            variant, d = bd.QUANT_VARIANTS[name], w.quant[name]
            q_max = d.q_max
            ints_d, deq_d, scale_d = d.ints[k], d.dequant[k].astype(np.float64), d.scale[k]
            c.check(ints_d.min() >= -q_max and ints_d.max() <= q_max, f"{name}: {k} ints in [-{q_max}, {q_max}]",
                    f"[{ints_d.min()}, {ints_d.max()}], {len(np.unique(ints_d))} levels used")
            minmax = variant.calibration == "minmax"
            expected_scale = np.abs(ref).max() / q_max if minmax else np.abs(ref).mean()
            c.check(rel_close(scale_d, expected_scale, 1e-6),
                    f"{name}: {k} scale = " + (f"max|W|/{q_max}" if minmax else "mean|W|"), f"{scale_d:.8g}")
            c.check(np.abs(ints_d * scale_d - deq_d).max() <= 1e-6 * scale_d, f"{name}: {k} dequant = int * scale")
            expected_ints, _ = bd.quantize_symmetric(baseline, k, variant)
            c.check(np.array_equal(ints_d, expected_ints), f"{name}: {k} ints = round(W/scale) exactly")
            recomputed = mse(ref, deq_d)
            stored = by_q[name]["per_layer_quantization_mse"][k]
            c.check(rel_close(recomputed, stored, 1e-3), f"{name}: {k} distribution MSE",
                    f"{recomputed:.4e} vs {stored:.4e}")

        zeros = float(np.mean(w.pruned_85_finetuned[k] == 0))
        stored = by_p["pruned_85"]["layer_sparsity"][k]
        c.check(abs(zeros - stored) < 1e-6, f"pruned_85: {k} zero share = layer sparsity",
                f"{zeros:.6f} vs {stored:.6f}")
        mask_kept = np.array_equal(w.pruned_85_oneshot[k] == 0, w.pruned_85_finetuned[k] == 0)
        c.check(mask_kept, f"pruned_85: {k} mask preserved through fine-tuning")


def check_checkpoints(c: Checks, w: bd.WeightDistributions, by_q: dict[str, bd.QuantizationResult]) -> None:
    for name in bd.PACKED_MODELS:
        variant = bd.QUANT_VARIANTS[name]
        path = variant.checkpoint_path
        if not path.exists():
            c.check(False, f"checkpoint: {path.name} exists")
            continue
        size = path.stat().st_size
        c.check(size == by_q[name]["dense_mpk_bytes"], f"checkpoint: {path.name} size = dense_mpk_bytes",
                f"{size} B")
        ckpt = bd.load_quant_checkpoint(path)
        header_ok = (ckpt.bits == variant.bits and ckpt.q_max == variant.q_max
                     and ckpt.calibration == variant.calibration)
        c.check(header_ok, f"checkpoint: {path.name} header",
                f"bits={ckpt.bits} q_max={ckpt.q_max} calibration={ckpt.calibration}")
        for layer in ckpt.layers:
            k = layer.name
            n = bd.WEIGHT_COUNTS[k]
            layout_ok = (layer.num_values == n
                         and len(layer.packed_values) == bd.packed_len(n, variant.bits)
                         and len(layer.bias) == bd.BIAS_SIZES[k]
                         and len(layer.scales) == variant.scale_count(k))
            c.check(layout_ok, f"checkpoint: {path.name}/{k} layout",
                    f"{len(layer.packed_values)} B for {n} weights")
            if k in w.baseline_fp32:
                q = bd.unpack_codes(layer.packed_values, variant.bits, variant.q_max, n)
                recomputed = mse(w.baseline_fp32[k], bd.dequantize_symmetric(q, layer.scales, k))
                stored = by_q[name]["per_layer_quantization_mse"][k]
                in_range = q.min() >= -variant.q_max and q.max() <= variant.q_max
                c.check(in_range and rel_close(recomputed, stored, 1e-3),
                        f"checkpoint: {path.name}/{k} decodes to stored MSE", f"{recomputed:.4e} vs {stored:.4e}")


def main() -> int:
    pruning, quant = bd.load_results()
    by_p = {r["model_name"]: r for r in pruning}
    by_q = {r["model_name"]: r for r in quant}
    base = by_p["baseline_fp32"]

    checks = Checks()
    check_schema(checks, pruning, quant)
    check_architecture(checks, base)
    check_pruning(checks, pruning, base)
    check_quantization_metrics(checks, quant)
    weights = bd.load_weight_distributions()
    check_weights(checks, weights, by_p, by_q)
    check_checkpoints(checks, weights, by_q)

    checks.report()
    return 1 if checks.failed else 0


if __name__ == "__main__":
    sys.exit(main())
