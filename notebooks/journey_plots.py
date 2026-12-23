from __future__ import annotations

from collections.abc import Mapping, Sequence
from io import BytesIO
from typing import Any, Final

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from IPython.display import Image as IPyImage
from IPython.display import display
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import FuncFormatter
from pandas.io.formats.style import Styler
from PIL import Image as PILImage

import benchmark_data as bd

# --- Style --------------------------------------------------------------------

DPI: Final = 150
SURFACE, INK, INK2, GRID, SHADE = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#f1f0ec"
TEACHER, STUDENT, PRUNING = "#7a7974", "#8a5cd0", "#2a78d6"
PER_TENSOR, PER_CHANNEL, ACCENT = "#eb6834", "#1baf7a", "#eda100"
ONESHOT: Final = "#8db8ea"
LAYER_COLORS: Final = dict(zip(bd.LAYERS, ["#b5d0f0", "#74a6e3", "#2a78d6", "#174a8a"]))

FIGURE_PREFIX: Final = "journey_"
megabytes: Final = FuncFormatter(lambda v, _: f"{v:g}")


def apply_style() -> None:
    """Matplotlib defaults shared by every figure (150 dpi, light surface, left titles)."""
    mpl.rcParams.update({
        "figure.dpi": DPI, "savefig.dpi": DPI,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.constrained_layout.use": True,
        "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 9, "axes.labelcolor": INK2, "axes.edgecolor": "#c9c8c2",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "legend.frameon": False, "legend.fontsize": 8,
        "lines.linewidth": 1.8, "lines.markersize": 6,
        "axes.unicode_minus": True,
    })
    pd.set_option("display.precision", 4)


def show(fig: Figure, name: str) -> None:
    """Displays the figure as a palette-quantized 150 dpi PNG and saves it to ``artifacts/figures``.

    The 256-colour palette keeps every embedded image small, so the executed
    notebook stays well below 3 MB.
    """
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    image = PILImage.open(buffer).convert("RGB").quantize(colors=256, method=PILImage.Quantize.MEDIANCUT)
    out = BytesIO()
    image.save(out, format="PNG", optimize=True)
    bd.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (bd.FIGURES_DIR / f"{FIGURE_PREFIX}{name}.png").write_bytes(out.getvalue())
    display(IPyImage(data=out.getvalue()))


def table(frame: pd.DataFrame, formats: Mapping[str, Any] | None = None, caption: str | None = None,
          bold: Sequence[int] = ()) -> Styler:
    """The notebook's table style: no index, explicit colours (readable on a dark theme too).

    ``bold`` lists the row positions to emphasise.
    """
    cell = f"padding: 6px 12px; border-bottom: 1px solid {GRID}; color: {INK}; background-color: {SURFACE};"
    styler = (
        frame.reset_index(drop=True).style
        .hide(axis="index")
        .format(dict(formats or {}), na_rep="—")
        .set_table_styles([
            {"selector": "", "props": "border-collapse: collapse; font-size: 13px;"},
            {"selector": "th", "props": f"{cell} background-color: {SHADE}; font-weight: 700; text-align: right;"},
            {"selector": "td", "props": f"{cell} text-align: right;"},
            {"selector": "caption", "props": f"caption-side: bottom; color: {INK2}; font-size: 12px; "
                                             "text-align: left; padding-top: 6px;"},
        ])
    )
    if bold:
        rows = set(bold)
        styler = styler.apply(lambda row: ["font-weight: 700;" if row.name in rows else ""] * len(row), axis=1)
    return styler.set_caption(caption) if caption else styler


def _suptitle(fig: Figure, title: str) -> None:
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")


def thousands(value: float) -> str:
    """``2398154`` -> ``2 398 154``."""
    return f"{value:,.0f}".replace(",", " ")


def _quant_color(name: str) -> str:
    return PER_CHANNEL if bd.QUANT_VARIANTS[name].per_channel else PER_TENSOR


# --- Section 0: journey map ---------------------------------------------------


def journey_map(teacher: bd.ModelCard, student: bd.ModelCard, prune_df: pd.DataFrame,
                quant_df: pd.DataFrame) -> None:
    """Flow of the experiment as it is implemented, with the measured numbers in every box."""
    pruned = prune_df[prune_df.target_sparsity > 0]
    boxes: dict[str, tuple[float, float, float, float, str, str]] = {
        "data": (0.15, 1.75, 1.75, 1.2, INK2,
                 "Fashion-MNIST\n60 000 train\n10 000 test"),
        "teacher": (2.75, 3.1, 2.55, 1.3, TEACHER,
                    f"ETAP 1 · TeacherCNN (FP32)\n{thousands(teacher.params)} parametrów\n"
                    f"{teacher.file_bytes / bd.MB:.2f} MB · accuracy {teacher.summary.accuracy:.2%}"),
        "student": (2.75, 0.15, 2.55, 1.3, STUDENT,
                    f"ETAP 2 · StudentCNN (FP32)\n{thousands(student.params)} parametrów\n"
                    f"{student.file_bytes / bd.MB:.2f} MB · accuracy {student.summary.accuracy:.2%}"),
        "pruning": (6.25, 3.45, 2.75, 1.15, PRUNING,
                    "ETAP 3 · Magnitude Pruning\n50–95% zer + 4 epoki fine-tuningu\n"
                    f"accuracy {pruned.finetuned_accuracy.min():.2%}–{pruned.finetuned_accuracy.max():.2%}"),
        "quant": (6.25, 1.75, 2.75, 1.15, PER_TENSOR,
                  "ETAP 4 · PTQ INT8 / INT4 / INT2\nbez treningu, 8 wariantów\n"
                  f"accuracy {quant_df.accuracy.min():.2%}–{quant_df.accuracy.max():.2%}"),
        "pareto": (10.1, 1.75, 1.75, 1.2, INK,
                   "ETAP 5\nAnaliza Pareto\nrozmiar vs accuracy"),
    }
    fig, ax = plt.subplots(figsize=(13.5, 5))
    ax.set(xlim=(0, 12), ylim=(0, 4.75))
    ax.axis("off")
    for x, y, w, h, color, text in boxes.values():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=SURFACE, edgecolor=color, linewidth=2.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.6, color=INK, linespacing=1.5)

    def edge(box: str, side: str, shift: float = 0.0) -> tuple[float, float]:
        x, y, w, h, _, _ = boxes[box]
        return (x + w if side == "right" else x, y + h / 2 + shift)

    def arrow(start: tuple[float, float], end: tuple[float, float], color: str = INK2, style: str = "-") -> None:
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, linestyle=style, shrinkA=3, shrinkB=3))

    arrow(edge("data", "right", 0.25), edge("teacher", "left"))
    arrow(edge("data", "right", -0.25), edge("student", "left"))
    arrow(edge("teacher", "right", 0.2), edge("pruning", "left"))
    arrow(edge("teacher", "right", -0.2), edge("quant", "left"))
    arrow(edge("pruning", "right"), edge("pareto", "left", 0.35))
    arrow(edge("quant", "right"), edge("pareto", "left"))
    arrow(edge("student", "right", -0.25), edge("pareto", "left", -0.35))

    # Knowledge distillation is the designed link between the two models, not an implemented one.
    tx, ty, tw, _, _, _ = boxes["teacher"]
    sx, sy, sw, sh, _, _ = boxes["student"]
    arrow((tx + tw / 2, ty), (sx + sw / 2, sy + sh), color=STUDENT, style=(0, (3, 3)))
    ax.text(tx + tw / 2 + 0.12, (ty + sy + sh) / 2, "Knowledge Distillation:\nopisana w Etapie 2,\nnie ma jej w kodzie",
            fontsize=7.6, color=STUDENT, va="center", ha="left", linespacing=1.4)
    ax.text(7.62, 3.175, "dwie niezależne gałęzie\nz tego samego checkpointu", fontsize=7.6, color=INK2,
            ha="center", va="center", linespacing=1.4)
    ax.set_title("Mapa podróży: przepływ eksperymentu tak, jak jest zaimplementowany w repozytorium")
    show(fig, "00_map")


# --- Sections 1 and 2: training and the two architectures ---------------------


def training_curves(histories: Mapping[bd.ModelName, pd.DataFrame], name: str) -> None:
    """Accuracy per epoch from Burn's logs; the last epoch is the saved checkpoint."""
    colors = {"TeacherCNN": TEACHER, "StudentCNN": STUDENT}
    fig, ax = plt.subplots(figsize=(11, 4.3))
    for model, history in histories.items():
        color = colors[model]
        ax.plot(history.epoch, history.valid_accuracy, marker="o", color=color, label=f"{model}: zbiór testowy")
        if history.train_accuracy.notna().any():
            ax.plot(history.epoch, history.train_accuracy, color=color, lw=1.1, ls="--",
                    label=f"{model}: zbiór treningowy")
        best = history.loc[history.valid_accuracy.idxmax()]
        last = history.iloc[-1]
        ax.annotate(f"zapisany checkpoint\n{last.valid_accuracy:.2f}%", (last.epoch, last.valid_accuracy),
                    xytext=(14, 0), textcoords="offset points", va="center", fontsize=8, color=color,
                    fontweight="bold")
        if best.epoch != last.epoch:
            ax.annotate(f"maksimum: {best.valid_accuracy:.2f}% (epoka {int(best.epoch)})",
                        (best.epoch, best.valid_accuracy), xytext=(0, 16), textcoords="offset points",
                        ha="center", fontsize=8, color=color)
            ax.annotate("", xy=(last.epoch, last.valid_accuracy + 0.25), xytext=(last.epoch, best.valid_accuracy),
                        arrowprops=dict(arrowstyle="->", color=INK, lw=1))
            ax.text(last.epoch - 0.3, last.valid_accuracy + 0.4 * (best.valid_accuracy - last.valid_accuracy),
                    f"{last.valid_accuracy - best.valid_accuracy:+.2f} pp\nw ostatniej epoce", ha="right",
                    va="center", fontsize=8, color=INK)
    epochs = next(iter(histories.values())).epoch
    top = max(h[["valid_accuracy", "train_accuracy"]].max().max() for h in histories.values())
    ax.set(xlabel="Epoka", ylabel="Accuracy [%]", xticks=epochs, xlim=(0.5, epochs.max() + 2.4), ylim=(None, top + 1.6))
    ax.set_title("Przebieg treningu z logów Burna (Adam, lr 3e-4, batch 64)")
    ax.legend(loc="lower right")
    show(fig, name)


def teacher_vs_student(teacher: bd.ModelCard, student: bd.ModelCard,
                       class_accuracy: Mapping[str, npt.NDArray[np.float64]]) -> None:
    """Cost of both models (parameters, MACs, file) and their accuracy, overall and per class."""
    fig = plt.figure(figsize=(13.5, 7.4))
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.15])
    colors = [TEACHER, STUDENT]
    names = ["TeacherCNN", "StudentCNN"]
    panels: list[tuple[str, float, float, Any, str]] = [
        ("Parametry", teacher.params, student.params, thousands, "{:.1f}× mniej"),
        ("MAC na obraz", teacher.macs, student.macs, thousands, "{:.1f}× mniej"),
        ("Checkpoint FP32 [MB]", teacher.file_bytes / bd.MB, student.file_bytes / bd.MB, "{:.2f}".format,
         "{:.1f}× mniej"),
    ]
    for column, (title, a, b, fmt, ratio) in enumerate(panels):
        ax = fig.add_subplot(grid[0, column])
        bars = ax.bar(names, [a, b], color=colors, width=0.62)
        ax.bar_label(bars, labels=[fmt(a), fmt(b)], padding=2, fontsize=8.5)
        ax.text(1, b + 0.22 * a, ratio.format(a / b), ha="center", fontsize=10, fontweight="bold", color=STUDENT)
        ax.set(ylim=(0, a * 1.18), yticks=[])
        ax.grid(False)
        ax.set_title(title)

    ax = fig.add_subplot(grid[0, 3])
    accuracy = [teacher.summary.accuracy * 100, student.summary.accuracy * 100]
    bars = ax.bar(names, accuracy, color=colors, width=0.62)
    ax.bar_label(bars, labels=[f"{v:.2f}%" for v in accuracy], padding=2, fontsize=8.5)
    ax.text(1, accuracy[1] + 2.2, f"{accuracy[1] - accuracy[0]:+.2f} pp", ha="center", fontsize=10,
            fontweight="bold", color=STUDENT)
    ax.set(ylim=(80, 94), ylabel="[%]")
    ax.set_title("Accuracy (test)")

    ax = fig.add_subplot(grid[1, :])
    positions = np.arange(len(bd.FASHION_MNIST_CLASSES))
    width = 0.38
    for offset, model, color in [(-width / 2, "TeacherCNN", TEACHER), (width / 2, "StudentCNN", STUDENT)]:
        values = class_accuracy[model] * 100
        bars = ax.bar(positions + offset, values, width, color=color, edgecolor=SURFACE, linewidth=1, label=model)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=1.5, fontsize=7.3, color=INK2)
    ax.set_xticks(positions, bd.FASHION_MNIST_CLASSES)
    ax.set(ylabel="Accuracy w klasie [%]", ylim=(40, 113))
    ax.set_title("Accuracy per klasa (1000 obrazów testowych na klasę)")
    ax.legend(loc="upper left", ncols=2)
    _suptitle(fig, "TeacherCNN vs StudentCNN: koszt modelu i dokładność")
    show(fig, "02_teacher_vs_student")


def soft_targets(logits: npt.NDArray[np.floating[Any]], labels: npt.NDArray[np.int64],
                 true_classes: Sequence[int] = (6, 0, 4), temperatures: Sequence[float] = (1.0, 4.0)) -> None:
    """Mean teacher output for a few true classes at two softmax temperatures."""
    fig, axes = plt.subplots(1, len(true_classes), figsize=(13.5, 4.2), sharey=True)
    positions = np.arange(len(bd.FASHION_MNIST_CLASSES))
    width = 0.4
    for ax, true_class in zip(axes, true_classes):
        for offset, temperature, color in zip((-width / 2, width / 2), temperatures, (TEACHER, ACCENT)):
            p = bd.mean_soft_targets(logits, labels, true_class, temperature) * 100
            bars = ax.bar(positions + offset, p, width, color=color, edgecolor=SURFACE, linewidth=0.8,
                          label=f"T = {temperature:g}")
            ax.bar_label(bars, labels=[f"{v:.0f}" if v >= 2 else "" for v in p], padding=1.5, fontsize=7,
                         color=INK2)
        ax.set_xticks(positions, bd.FASHION_MNIST_CLASSES, rotation=55, ha="right", fontsize=7.5)
        ax.get_xticklabels()[true_class].set_fontweight("bold")
        ax.set_title(f"Prawdziwa klasa: {bd.FASHION_MNIST_CLASSES[true_class]}")
    axes[0].set(ylabel="Średnie prawdopodobieństwo [%]", ylim=(0, 100))
    axes[0].legend(loc="upper right")
    _suptitle(fig, "„Ciemna wiedza” TeacherCNN: średni rozkład softmax(z / T) na zbiorze testowym")
    show(fig, "02_soft_targets")


# --- Section 3: pruning -------------------------------------------------------


def pruning_accuracy(prune_df: pd.DataFrame, teacher_peak: float) -> None:
    """One-shot degradation and fine-tuned recovery for 0-95% global sparsity."""
    # The sweep is 0, 50, 75, 85, 90, 95%: evenly spaced positions keep the dense end readable.
    x = np.arange(len(prune_df))
    baseline = prune_df.loc[0, "finetuned_accuracy"] * 100
    fig, ax = plt.subplots(figsize=(11, 4.9))
    ax.axhline(baseline, color=TEACHER, ls=":", lw=1.4)
    ax.text(x[-1] + 0.3, baseline - 0.35, f"checkpoint TeacherCNN\n{baseline:.2f}%", va="top", fontsize=7.8,
            color=INK2)
    ax.axhline(teacher_peak, color=TEACHER, ls=(0, (1, 3)), lw=1.2)
    ax.text(x[-1] + 0.3, teacher_peak + 0.3, f"maks. TeacherCNN\nw treningu: {teacher_peak:.2f}%", va="bottom",
            fontsize=7.8, color=INK2)
    ax.plot(x, prune_df.oneshot_accuracy * 100, ls="--", marker="s", color=ONESHOT,
            label="One-Shot (bez dotrenowania)")
    ax.plot(x, prune_df.finetuned_accuracy * 100, marker="o", color=PRUNING,
            label="Fine-Tuned (4 epoki, MaskEnforcer)")
    for position, (_, r) in zip(x, prune_df.iterrows()):
        if r.target_sparsity == 0:
            continue
        ax.annotate(f"{r.finetuned_accuracy:.2%}", (position, r.finetuned_accuracy * 100), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=8, color=PRUNING, fontweight="bold")
        ax.annotate(f"{r.oneshot_accuracy:.2%}", (position, r.oneshot_accuracy * 100), xytext=(0, -13),
                    textcoords="offset points", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, [f"{t:.0%}" for t in prune_df.target_sparsity])
    ax.set(xlabel="Docelowa rzadkość globalna (pozycje równoodległe)", ylabel="Accuracy (test, 10 000 obrazów) [%]",
           ylim=(71, 94.5), xlim=(-0.4, x[-1] + 1.35))
    ax.set_title("Degradacja (One-Shot) i odbudowa (Fine-Tuned) dokładności po global magnitude pruning")
    ax.legend(loc="lower left")
    show(fig, "03_pruning_accuracy")


def layer_sparsity(prune_df: pd.DataFrame) -> None:
    """Share of zero weights per layer under one global threshold."""
    pruned = prune_df[prune_df.target_sparsity > 0].reset_index(drop=True)
    groups = np.arange(len(pruned))
    width = 0.2
    fig, ax = plt.subplots(figsize=(11.5, 4.9))
    for i, layer in enumerate(bd.LAYERS):
        values = pruned[f"sparsity_{layer}"] * 100
        bars = ax.bar(groups + (i - 1.5) * width, values, width, color=LAYER_COLORS[layer], edgecolor=SURFACE,
                      linewidth=1.2, label=f"{layer} ({thousands(bd.WEIGHT_COUNTS[layer])} wag)")
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=1.5, fontsize=7, color=INK2)
    for group, target in zip(groups, pruned.target_sparsity * 100):
        ax.hlines(target, group - 2 * width, group + 2 * width, color=INK, lw=1.0, ls=(0, (2, 2)))
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=INK, lw=1.0, ls=(0, (2, 2))))
    labels.append("cel globalny")
    ax.legend(handles, labels, loc="upper left", ncols=5, fontsize=7.8)
    ax.set_xticks(groups, [f"pruned_{round(t * 100)}" for t in pruned.target_sparsity])
    ax.set(ylabel="Zerowe wagi w warstwie [%]", ylim=(0, 116))
    ax.set_title("Rzadkość per warstwa przy jednym progu globalnym")
    show(fig, "03_layer_sparsity")


def pruning_sizes(prune_df: pd.DataFrame) -> None:
    """Dense checkpoint vs zstd vs the theoretical CSR size, with the CSR break-even."""
    x = prune_df.target_sparsity * 100
    dense = prune_df.loc[0, "dense_mpk_bytes"]
    break_even = bd.csr_break_even(dense) * 100
    grid = np.linspace(0, 0.97, 300)
    fig, ax = plt.subplots(figsize=(11.5, 4.9))
    ax.axvspan(-3, break_even, color=SHADE, zorder=0)
    ax.text(break_even / 2, 24, "CSR większy niż tablica gęsta", ha="center", va="top", fontsize=8, color=INK2)
    ax.plot(grid * 100, bd.csr_bytes_curve(grid) / bd.MB, color=ACCENT, ls="--", lw=1.2)
    ax.plot(x, prune_df.theoretical_csr_bytes / bd.MB, "D", color=ACCENT, ms=6.5,
            label="teoretyczny CSR (8 B na niezerową wagę)")
    ax.plot(x, prune_df.dense_mpk_bytes / bd.MB, marker="o", color=TEACHER, label="Dense .mpk (zera jako FP32)")
    ax.plot(x, prune_df.zstd_compressed_bytes / bd.MB, marker="o", color=PRUNING, label="Dense .mpk + zstd (poziom 3)")
    ax.axvline(break_even, color=INK2, lw=1, ls=":")
    ax.annotate(f"punkt opłacalności CSR ≈ {break_even:.0f}%\n4 B wartość + 4 B indeks kolumny\n= 2 × 4 B wagi gęstej",
                (break_even, 0.75), xytext=(8, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
    for _, r in prune_df.iterrows():
        s = r.target_sparsity * 100
        ax.annotate(f"{r.zstd_compressed_bytes / bd.MB:.2f}", (s, r.zstd_compressed_bytes / bd.MB),
                    xytext=(5, -14) if s == 0 else (-5, -13), textcoords="offset points",
                    ha="left" if s == 0 else "right", fontsize=7.8, color=PRUNING)
        if s != 50:  # at 50% CSR equals the dense size; the break-even note covers it
            ax.annotate(f"{r.theoretical_csr_bytes / bd.MB:.2f}", (s, r.theoretical_csr_bytes / bd.MB),
                        xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.8, color="#a87200")
    ax.annotate(f"{dense / bd.MB:.2f} MB na każdym poziomie", (95, dense / bd.MB), xytext=(0, 7),
                textcoords="offset points", ha="right", fontsize=7.8, color=INK2)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(megabytes)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20])
    ax.set(xlabel="Rzadkość globalna [%]", ylabel="Rozmiar [MB] (skala log)", xticks=x, xlim=(-3, 98),
           ylim=(0.45, 27))
    ax.set_title("Rozmiar reprezentacji: Dense .mpk vs zstd vs teoretyczny CSR")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.22))
    show(fig, "03_pruning_sizes")


# --- Section 4: quantization --------------------------------------------------


def bitwidth_accuracy(quant_df: pd.DataFrame) -> None:
    """Accuracy after PTQ for every bit width, per-tensor next to per-channel."""
    q = quant_df.set_index("model_name")
    baseline = bd.BASELINE_ACCURACY * 100
    groups = [("INT8\n255 poziomów", "quant_int8"), ("INT4\n15 poziomów", "quant_int4"),
              ("INT2 MinMax\n3 poziomy", "quant_int2"), ("INT2 AbsMean\n3 poziomy", "quant_int2_absmean")]
    width = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 4.9))
    bar = ax.bar([0], [baseline], width, color=TEACHER)
    ax.bar_label(bar, labels=[f"{baseline:.2f}%"], padding=2, fontsize=8.5, fontweight="bold")
    for offset, suffix, color, label in [(-width / 2, "per_tensor", PER_TENSOR, "per_tensor (1 skala na warstwę)"),
                                         (width / 2, "per_channel", PER_CHANNEL,
                                          "per_channel (skala na kanał wyjściowy)")]:
        values = [q.loc[f"{prefix}_{suffix}", "accuracy"] * 100 for _, prefix in groups]
        bars = ax.bar(np.arange(1, len(groups) + 1) + offset, values, width, color=color, edgecolor=SURFACE,
                      linewidth=1.2, label=label)
        ax.bar_label(bars, labels=[f"{v:.2f}%" for v in values], padding=2, fontsize=8.5, fontweight="bold")
    ax.axhline(baseline, color=TEACHER, ls=":", lw=1.3)
    ax.axhline(10, color=INK2, ls=":", lw=1.1)
    ax.text(4.62, 12, "stała predykcja\n= 10%", fontsize=7.8, color=INK2, va="bottom")
    ax.set_xticks(range(len(groups) + 1), ["FP32\n(TeacherCNN)"] + [label for label, _ in groups])
    ax.set(ylabel="Accuracy (test) [%]", ylim=(0, 100), xlim=(-0.5, 5.05))
    ax.set_title("Degradacja accuracy względem szerokości bitowej (PTQ tylko wag, bez dotrenowania)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86))
    show(fig, "04_bitwidth_accuracy")


def quantization_error(quant_df: pd.DataFrame, weight_power: Mapping[str, float]) -> None:
    """Weight reconstruction error per layer: absolute (MSE) and relative (SQNR) for INT8 and INT4.

    ``weight_power`` is ``mean(W²)`` of every FP32 layer, the signal power of the SQNR.
    """
    q = quant_df.set_index("model_name")
    series = [("quant_int8_per_tensor", 0.5), ("quant_int8_per_channel", 0.5),
              ("quant_int4_per_tensor", 1.0), ("quant_int4_per_channel", 1.0)]
    positions = np.arange(len(bd.LAYERS))
    width = 0.2
    fig, (ax_mse, ax_sqnr) = plt.subplots(1, 2, figsize=(14, 5))
    for i, (name, alpha) in enumerate(series):
        mse = np.array([q.loc[name, f"mse_{layer}"] for layer in bd.LAYERS])
        sqnr = 10 * np.log10(np.array([weight_power[layer] for layer in bd.LAYERS]) / mse)
        style = dict(color=_quant_color(name), alpha=alpha, edgecolor=SURFACE, linewidth=1,
                     label=bd.display_name(name))
        offsets = positions + (i - 1.5) * width
        bars = ax_mse.bar(offsets, mse, width, **style)
        ax_mse.bar_label(bars, labels=[f"{v:.1e}" for v in mse], padding=2, fontsize=6.6, rotation=90, color=INK2)
        bars = ax_sqnr.bar(offsets, sqnr, width, **style)
        ax_sqnr.bar_label(bars, labels=[f"{v:.0f}" for v in sqnr], padding=2, fontsize=7.5, color=INK2)
    ticks = [f"{layer}\n{thousands(bd.WEIGHT_COUNTS[layer])} wag" for layer in bd.LAYERS]
    ax_mse.set_yscale("log")
    ax_mse.set_xticks(positions, ticks)
    ax_mse.set(ylabel="MSE = mean((W − Ŵ)²), skala log", ylim=(2e-8, 6e-2))
    ax_mse.set_title("A. Błąd bezwzględny: MSE rekonstrukcji wag")
    ax_mse.legend(loc="upper right", ncols=2, fontsize=7.6)
    ax_sqnr.set_xticks(positions, ticks)
    ax_sqnr.set(ylabel="SQNR = 10·log₁₀(mean(W²) / MSE) [dB]", ylim=(0, 62))
    ax_sqnr.set_title("B. Błąd względny: SQNR (wyżej = lepiej)")
    _suptitle(fig, "Błąd rekonstrukcji wag per warstwa: INT8 i INT4, per_tensor vs per_channel")
    show(fig, "04_quantization_error")


def weight_histograms(weights: bd.WeightDistributions, layer: str = "linear1", limit: float = 0.12) -> None:
    """Weight distribution of one layer: continuous FP32, pruned, and the discrete INT8/INT4/INT2 levels."""
    edges = np.arange(-limit, limit + 1e-9, 0.0005)
    baseline = weights.baseline_fp32[layer]
    base_counts, _ = np.histogram(baseline, bins=edges)
    pruned = weights.pruned_85_finetuned[layer]

    def quant_panel(name: str) -> tuple[str, npt.NDArray[np.float32], str, str]:
        d = weights.quant[name]
        ints = d.ints[layer]
        nonzero = int(np.count_nonzero(ints))
        # A share rounded to 100.00% would hide the few weights that survive.
        zeros = f"q ≠ 0: tylko {nonzero} wag" if nonzero < 1000 else f"q = 0: {1 - nonzero / ints.size:.2%} wag"
        note = f"krok s = {d.scale[layer]:.4f}\nużyte poziomy: {len(np.unique(ints))} z {2 * d.q_max + 1}\n{zeros}"
        if d.scale[layer] * d.q_max > limit:
            note += f"\npoziomy sięgają ±{d.scale[layer] * d.q_max:.3f} (poza osią)"
        return f"{bd.display_name(name)}: {2 * d.q_max + 1} poziomów", d.dequant[layer], PER_TENSOR, note

    panels = [
        ("FP32 (TeacherCNN): rozkład ciągły", baseline, TEACHER,
         f"N = {thousands(baseline.size)}\nσ = {baseline.std():.4f}, max|w| = {np.abs(baseline).max():.4f}\n"
         f"|w| < 1e-6: {np.mean(np.abs(baseline) < 1e-6):.1%} (martwe neurony)"),
        ("Pruned 85% + FT: pik w zerze", pruned, PRUNING,
         f"w = 0: {np.mean(pruned == 0):.1%} wag\nmaska utrzymana przez MaskEnforcer"),
        quant_panel("quant_int8_per_tensor"),
        quant_panel("quant_int4_per_tensor"),
        quant_panel("quant_int2_per_tensor"),
        quant_panel("quant_int2_absmean_per_tensor"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.2), sharex=True, sharey=True)
    for ax, (title, values, color, note) in zip(axes.ravel(), panels):
        counts, _ = np.histogram(values, bins=edges)
        ax.stairs(counts, edges, fill=True, color=color, alpha=0.9)
        if values is not baseline:
            ax.stairs(base_counts, edges, color=INK2, lw=0.8, label="FP32 (odniesienie)")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.text(0.02, 0.96, note, transform=ax.transAxes, va="top", fontsize=7.8, color=INK2, linespacing=1.45)
    axes[0, 1].legend(loc="upper right", fontsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Liczba wag (skala log)")
    for ax in axes[1]:
        ax.set_xlabel(f"wartość wagi (oś obcięta do ±{limit:g})")
    axes[0, 0].set(xlim=(-limit, limit), ylim=(0.6, 3e7))
    _suptitle(fig, f"Rozkład wag {layer}: ciągły FP32 → rzadki po pruningu → dyskretne poziomy INT8 / INT4 / INT2")
    show(fig, "04_weight_histograms")


# --- Section 5: summary -------------------------------------------------------


def _pareto_points(teacher: bd.ModelCard, student: bd.ModelCard, prune_df: pd.DataFrame,
                   quant_df: pd.DataFrame) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = [
        dict(name="TeacherCNN", x=teacher.zstd_bytes / bd.MB, y=teacher.summary.accuracy * 100, color=TEACHER,
             marker="o", filled=True),
        dict(name="StudentCNN", x=student.zstd_bytes / bd.MB, y=student.summary.accuracy * 100, color=STUDENT,
             marker="*", filled=True),
    ]
    for _, r in prune_df[prune_df.target_sparsity > 0].iterrows():
        points.append(dict(name=r.model_name, x=r.zstd_compressed_bytes / bd.MB, y=r.finetuned_accuracy * 100,
                           color=PRUNING, marker="o", filled=True))
    markers = {8: "D", 4: "s", 2: "^"}
    for _, r in quant_df.iterrows():
        variant = bd.QUANT_VARIANTS[r.model_name]
        marker = "v" if variant.calibration == "absmean" else markers[variant.bits]
        points.append(dict(name=r.model_name, x=r.zstd_compressed_bytes / bd.MB, y=r.accuracy * 100,
                           color=_quant_color(r.model_name), marker=marker, filled=True))
    for point in points:
        point["label"] = bd.display_name(point["name"])
    return points


def pareto_front(points: Sequence[Mapping[str, Any]], min_accuracy: float) -> list[Mapping[str, Any]]:
    """Models no other model beats on both axes (smaller after zstd and more accurate)."""
    front: list[Mapping[str, Any]] = []
    best = -np.inf
    for point in sorted((p for p in points if p["y"] >= min_accuracy), key=lambda p: p["x"]):
        if point["y"] > best:
            front.append(point)
            best = point["y"]
    return front


def pareto(teacher: bd.ModelCard, student: bd.ModelCard, prune_df: pd.DataFrame, quant_df: pd.DataFrame,
           highlight: Sequence[str] = ("quant_int4_per_channel", "pruned_90")) -> list[str]:
    """Size after zstd vs accuracy for every model; returns the names on the Pareto front."""
    points = _pareto_points(teacher, student, prune_df, quant_df)
    baseline = teacher.summary.accuracy * 100
    front = pareto_front(points, baseline - 1)
    zoom_x, zoom_y = (0.2, 13), (85.6, 91.4)

    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1, 1.5]})
    for ax in (ax_full, ax_zoom):
        for p in points:
            size = 260 if p["marker"] == "*" else 95
            ax.scatter(p["x"], p["y"], s=size, marker=p["marker"], color=p["color"], edgecolor=SURFACE,
                       linewidth=1.2, zorder=3)
        for name in highlight:
            p = next(q for q in points if q["name"] == name)
            ax.scatter(p["x"], p["y"], s=520, facecolor="none", edgecolor=INK, linewidth=1.4, zorder=4)
        ax.axhline(baseline, color=TEACHER, ls=":", lw=1.2)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(megabytes)
        ax.set_xlabel("Rozmiar modelu po zstd [MB] (skala log)")
    ax_zoom.step([p["x"] for p in front], [p["y"] for p in front], where="post", color=INK2, lw=1.1, ls="--",
                 zorder=1)

    ax_full.set(xlim=(0.003, 15), ylim=(0, 97), ylabel="Accuracy (test) [%]")
    ax_full.set_xticks([0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10])
    ax_full.axhline(10, color=INK2, ls=":", lw=1.1)
    ax_full.add_patch(Rectangle((zoom_x[0], zoom_y[0]), zoom_x[1] - zoom_x[0], zoom_y[1] - zoom_y[0], fill=False,
                                edgecolor=INK2, lw=0.9, ls="--", zorder=1))
    ax_full.text(zoom_x[0], zoom_y[0] - 2, "obszar panelu B", fontsize=7.5, color=INK2, va="top")
    full_offsets = {
        "quant_int4_per_tensor": (-10, -4, "right"),
        "quant_int2_per_tensor": (8, 14, "left"), "quant_int2_per_channel": (8, 0, "left"),
        "quant_int2_absmean_per_tensor": (-10, -2, "right"), "quant_int2_absmean_per_channel": (-10, 4, "right"),
    }
    for p in points:
        if p["name"] in full_offsets:
            dx, dy, ha = full_offsets[p["name"]]
            ax_full.annotate(f"{p['label']}\n{p['y']:.2f}% · {p['x']:.3f} MB", (p["x"], p["y"]), xytext=(dx, dy),
                             textcoords="offset points", ha=ha, va="center", fontsize=7.5, color=INK)
    ax_full.set_title("A. Pełny zakres (w tym INT2 i INT4 per-tensor)")

    ax_zoom.set(xlim=zoom_x, ylim=zoom_y)
    ax_zoom.set_xticks([0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 10])
    notes = {"quant_int4_per_channel": "najlepszy bez dotrenowania",
             "pruned_90": "wybrany punkt pruningu",
             "StudentCNN": "mniejsza architektura, trening od zera"}
    zoom_offsets = {
        "TeacherCNN": (-10, 14, "right"), "StudentCNN": (4, 22, "left"),
        "pruned_50": (0, 14, "center"), "pruned_75": (0, 14, "center"), "pruned_85": (16, -18, "left"),
        "pruned_90": (0, -36, "center"), "pruned_95": (-16, 0, "right"),
        "quant_int8_per_tensor": (0, -17, "center"), "quant_int8_per_channel": (10, 13, "left"),
        "quant_int4_per_channel": (-18, 0, "right"),
    }
    for p in points:
        if p["name"] in zoom_offsets:
            dx, dy, ha = zoom_offsets[p["name"]]
            note = f"\n{notes[p['name']]}" if p["name"] in notes else ""
            ax_zoom.annotate(f"{p['label']}{note}\n{p['y']:.2f}% · {p['x']:.2f} MB", (p["x"], p["y"]),
                             xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=7.6,
                             color=INK, fontweight="bold" if p["name"] in highlight else "normal")
    ax_zoom.set_title("B. Zoom: modele bez straty większej niż 1 pp względem TeacherCNN")
    handles = [
        Line2D([], [], marker="o", ls="", color=TEACHER, ms=8, label="TeacherCNN FP32"),
        Line2D([], [], marker="*", ls="", color=STUDENT, ms=13, label="StudentCNN FP32"),
        Line2D([], [], marker="o", ls="", color=PRUNING, ms=8, label="Pruning + fine-tuning"),
        Line2D([], [], marker="s", ls="", color=PER_TENSOR, ms=7, label="PTQ per-tensor"),
        Line2D([], [], marker="s", ls="", color=PER_CHANNEL, ms=7, label="PTQ per-channel"),
        Line2D([], [], marker="D", ls="", color=INK2, ms=6, label="INT8"),
        Line2D([], [], marker="s", ls="", color=INK2, ms=6.5, label="INT4"),
        Line2D([], [], marker="^", ls="", color=INK2, ms=7, label="INT2 MinMax"),
        Line2D([], [], marker="v", ls="", color=INK2, ms=7, label="INT2 AbsMean"),
        Line2D([], [], color=INK2, ls="--", lw=1.1, label="front Pareto"),
    ]
    ax_zoom.legend(handles=handles, loc="center right", bbox_to_anchor=(1.0, 0.45), fontsize=7.5, ncols=2)
    _suptitle(fig, "Mapa kompromisów: rozmiar po zstd vs test accuracy (wszystkie etapy projektu)")
    show(fig, "05_pareto")
    return [p["name"] for p in front]


def latency(prune_df: pd.DataFrame, quant_df: pd.DataFrame) -> None:
    """Latency of every compressed model relative to the FP32 baseline of its own run.

    The shaded band is the spread of the pruned models. They run exactly the dense
    computation of the baseline, so their spread is the noise of the measurement itself.
    """
    pruned = prune_df[prune_df.target_sparsity > 0]
    rows = [(bd.display_name(r.model_name), r.relative_latency, r.inference_latency_ms, PRUNING)
            for _, r in pruned.iterrows()]
    rows += [(bd.display_name(r.model_name), r.relative_latency, r.inference_latency_ms, _quant_color(r.model_name))
             for _, r in quant_df.iterrows()]
    positions = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.axvspan(pruned.relative_latency.min(), pruned.relative_latency.max(), color=SHADE, zorder=0)
    ax.axvline(1, color=TEACHER, lw=1.4, ls=":")
    for position, (_, relative, milliseconds, color) in zip(positions, rows):
        ax.hlines(position, 1, relative, color=color, lw=2)
        ax.plot(relative, position, "o", color=color, ms=7)
        ax.annotate(f"{relative:.2f}×  ({milliseconds:.0f} ms)", (relative, position),
                    xytext=(9 if relative >= 1 else -9, 0), textcoords="offset points",
                    ha="left" if relative >= 1 else "right", va="center", fontsize=7.8, color=INK)
    ax.set_yticks(positions, [label for label, *_ in rows])
    ax.set(xlabel="Latencja pełnego przebiegu testowego względem TeacherCNN FP32 z tego samego uruchomienia [×]",
           xlim=(0.6, 1.8), ylim=(-0.7, len(rows) - 0.3))
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[
        Patch(color=SHADE, label="rozrzut modeli po pruningu (te same obliczenia co baseline)"),
        Line2D([], [], color=TEACHER, ls=":", lw=1.4, label="TeacherCNN FP32 = 1.00×"),
        Line2D([], [], marker="o", color=PRUNING, lw=2, label="Pruning + FT"),
        Line2D([], [], marker="o", color=PER_TENSOR, lw=2, label="PTQ per-tensor"),
        Line2D([], [], marker="o", color=PER_CHANNEL, lw=2, label="PTQ per-channel"),
    ], loc="lower right", fontsize=7.8)
    ax.set_title("Latencja na wgpu: brak trendu, różnice mieszczą się w rozrzucie pomiaru")
    show(fig, "05_latency")
