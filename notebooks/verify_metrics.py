"""Consistency checks for Stage 1 (pruning) and Stage 2 (int8 PTQ) artifacts.

Independently recomputes the derived quantities stored in artifacts/metrics/
(theoretical sizes, layer sparsity, quantization MSE, int8 reconstruction)
from the exported weights and the documented formulas. Exits with status 1 if
any check fails.

    .venv/Scripts/python notebooks/verify_metrics.py
"""

from __future__ import annotations

import math
import sys

import numpy as np

import benchmark_data as bd

PRUNING_KEYS = {
    "model_name", "target_sparsity", "actual_global_sparsity", "layer_sparsity",
    "oneshot_accuracy", "oneshot_loss", "finetuned_accuracy", "finetuned_loss",
    "inference_latency_ms", "dense_mpk_bytes", "zstd_compressed_bytes", "theoretical_csr_bytes",
}
QUANT_KEYS = {
    "model_name", "quant_scheme", "accuracy", "loss", "accuracy_delta_vs_baseline",
    "inference_latency_ms", "dense_mpk_bytes", "zstd_compressed_bytes", "theoretical_int8_bytes",
    "per_layer_quantization_mse", "per_layer_quantization_sse",
}
PRUNING_MODELS = ["baseline_fp32", "pruned_50", "pruned_75", "pruned_85", "pruned_90", "pruned_95"]
QUANT_MODELS = ["quant_int8_per_tensor", "quant_int8_per_channel"]

results: list[tuple[bool, str, str]] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    results.append((bool(ok), name, detail))


def rel_close(a: float, b: float, rel: float) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=0.0)


def main() -> int:
    pruning, quant = bd.load_results()
    by_p = {r["model_name"]: r for r in pruning}
    by_q = {r["model_name"]: r for r in quant}

    # --- schema --------------------------------------------------------------
    check(sorted(by_p) == sorted(PRUNING_MODELS), "pruning: model set", f"{sorted(by_p)}")
    check(sorted(by_q) == sorted(QUANT_MODELS), "quantization: model set", f"{sorted(by_q)}")
    for r in pruning:
        missing = PRUNING_KEYS - r.keys()
        check(not missing, f"pruning: keys {r['model_name']}", f"missing={sorted(missing)}")
        check(set(r["layer_sparsity"]) == set(bd.LAYERS), f"pruning: layers {r['model_name']}")
    for r in quant:
        missing = QUANT_KEYS - r.keys()
        check(not missing, f"quantization: keys {r['model_name']}", f"missing={sorted(missing)}")
        check(set(r["per_layer_quantization_mse"]) == set(bd.LAYERS), f"quantization: layers {r['model_name']}")

    # --- architecture ---------------------------------------------------------
    check(bd.TOTAL_PARAMS == 2_398_154, "architecture: parameter count", f"{bd.TOTAL_PARAMS:,}")
    base = by_p["baseline_fp32"]
    check(base["finetuned_accuracy"] == bd.BASELINE_ACCURACY, "baseline accuracy = 0.8644",
          f"{base['finetuned_accuracy']}")
    overhead = base["dense_mpk_bytes"] - bd.TOTAL_PARAMS * 4
    check(0 <= overhead < 4096, "baseline .mpk = 4 B/param + small header", f"header={overhead} B")

    # --- pruning ----------------------------------------------------------------
    for r in pruning:
        ls = r["layer_sparsity"]
        weighted = sum(ls[k] * bd.WEIGHT_COUNTS[k] for k in bd.LAYERS) / bd.TOTAL_WEIGHTS
        check(abs(weighted - r["actual_global_sparsity"]) < 1e-6,
              f"pruning: layer sparsity sums to global ({r['model_name']})",
              f"{weighted:.7f} vs {r['actual_global_sparsity']:.7f}")
        csr = sum(bd.WEIGHT_COUNTS[k] * (1 - ls[k]) * 8 + (bd.CSR_ROWS[k] + 1) * 4 for k in bd.LAYERS)
        check(abs(math.ceil(csr) - r["theoretical_csr_bytes"]) <= 2,
              f"pruning: theoretical_csr_bytes ({r['model_name']})",
              f"{math.ceil(csr)} vs {r['theoretical_csr_bytes']}")
        check(r["dense_mpk_bytes"] == base["dense_mpk_bytes"],
              f"pruning: dense size unchanged ({r['model_name']})")
    breakeven = bd.csr_break_even(base["dense_mpk_bytes"])
    check(abs(breakeven - 0.5) < 1e-3, "pruning: CSR break-even at ~50% sparsity", f"{breakeven:.5f}")

    # --- quantization metrics ------------------------------------------------------
    for r in quant:
        check(abs(r["accuracy_delta_vs_baseline"] - (r["accuracy"] - bd.BASELINE_ACCURACY)) < 1e-9,
              f"quantization: accuracy delta ({r['model_name']})")
        per_channel = r["model_name"].endswith("per_channel")
        expected = sum(
            bd.WEIGHT_COUNTS[k]
            + 4 * (bd.WEIGHT_SHAPES[k][bd.CHANNEL_AXIS[k]] if per_channel else 1)
            + 4 * bd.BIAS_SIZES[k]
            for k in bd.LAYERS
        )
        check(expected == r["theoretical_int8_bytes"], f"quantization: theoretical_int8_bytes ({r['model_name']})",
              f"{expected} vs {r['theoretical_int8_bytes']}")
        for k in bd.LAYERS:
            mse, sse = r["per_layer_quantization_mse"][k], r["per_layer_quantization_sse"][k]
            check(rel_close(mse * bd.WEIGHT_COUNTS[k], sse, 1e-9),
                  f"quantization: SSE = MSE*N ({r['model_name']}/{k})")

    # --- weights ----------------------------------------------------------------------
    w = bd.load_weight_distributions()
    for k in ["conv1", "linear1"]:
        ref = w["baseline_fp32"][k].astype(np.float64)
        check(ref.size == bd.WEIGHT_COUNTS[k], f"weights: baseline {k} size", f"{ref.size}")

        ints, deq, scale = w["quant_int8"][k], w["quant_dequant"][k].astype(np.float64), w["quant_scale"][k]
        check(ints.min() >= -127 and ints.max() <= 127, f"per-tensor: {k} ints in [-127, 127]",
              f"[{ints.min()}, {ints.max()}]")
        err = np.abs(ints * scale - deq).max()
        check(err <= 1e-3 * scale, f"per-tensor: {k} dequant = int8 * scale", f"max err {err:.2e}")
        check(rel_close(scale, np.abs(ref).max() / 127, 1e-6), f"per-tensor: {k} scale = max|W|/127",
              f"{scale:.8g}")
        mse = float(np.mean((ref - deq) ** 2))
        stored = by_q["quant_int8_per_tensor"]["per_layer_quantization_mse"][k]
        check(rel_close(mse, stored, 1e-3), f"per-tensor: {k} MSE recomputed", f"{mse:.4e} vs {stored:.4e}")

        pc_ints, pc_scales = bd.per_channel_int8(w["baseline_fp32"][k], k)
        pc_deq = bd.dequantize_per_channel(pc_ints, pc_scales, k).astype(np.float64)
        mse = float(np.mean((ref - pc_deq) ** 2))
        stored = by_q["quant_int8_per_channel"]["per_layer_quantization_mse"][k]
        check(rel_close(mse, stored, 1e-3), f"per-channel: {k} MSE recomputed", f"{mse:.4e} vs {stored:.4e}")

        zeros = float(np.mean(w["pruned_85_finetuned"][k] == 0))
        stored = by_p["pruned_85"]["layer_sparsity"][k]
        check(abs(zeros - stored) < 1e-6, f"pruned_85: {k} zero share = layer sparsity",
              f"{zeros:.6f} vs {stored:.6f}")
        mask_kept = np.array_equal(w["pruned_85_oneshot"][k] == 0, w["pruned_85_finetuned"][k] == 0)
        check(mask_kept, f"pruned_85: {k} mask preserved through fine-tuning")

    # --- report -----------------------------------------------------------------------
    width = max(len(name) for _, name, _ in results)
    for ok, name, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<{width}}  {detail}")
    failed = sum(not ok for ok, _, _ in results)
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
