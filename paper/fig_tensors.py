"""Standalone renderers for the approved H main and J8 supplement figures.

The caller supplies already reduced scientific data. This module handles only
figure layout, labels, styling, and exports; it has no workshop or data-file
dependencies.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np


# Sampled from Scientific Colour Maps oslo/lipari v8, via cmcrameri 1.10.
# These values are embedded so production rendering does not need cmcrameri.
ROLE_COLORS = (
    (0.051245, 0.096126, 0.146191),
    (0.103203, 0.265984, 0.428328),
    (0.311961, 0.481232, 0.738357),
    (0.577037, 0.655270, 0.789496),
    (0.847964, 0.855881, 0.869677),
    (0.645983, 0.384501, 0.402616),
    (0.915540, 0.534347, 0.409251),
)
LINE_COLORS = {"C": ROLE_COLORS[2], "K": (0.723361, 0.391808, 0.384300)}
GROUP_LABELS = ["Normal diagonal", "Normal coupling", "Shear diagonal",
                "Normal–shear", "Shear–shear", "Diagonal", "Off-diagonal"]

# The approved J8 design suppresses these eight labels because their segments
# do not have enough room. This is a display choice, not a scientific input.
HIDDEN_LABELS = {
    ("3D_C", "3d-energy-mpnn-h128-l5", 1),
    ("3D_C", "3d-energy-mpnn-h128-l5-augment", 1),
    ("3D_C", "3d-energy-mpnn-h128-l5", 3),
    ("3D_C", "3d-energy-mpnn-h128-l5-augment", 3),
    ("3D_C", "3d-energy-mpnn-h128-l5", 4),
    ("3D_C", "3d-energy-mpnn-h128-l5-augment", 4),
    ("3D_C", "3d-energy-mpnn-h128-l5-canon", 4),
    ("3D_C", "3d-energy-e3nnv3-l5", 4),
}
E3NN_SHEAR_LABEL = ("3D_C", "3d-energy-e3nnv3-l5", 2)

MAIN_WIDTH = 173.8 / 25.4 + 0.8
SUPPLEMENT_WIDTH = 16.8
SUPPLEMENT_HEIGHT = 10.5
SUPPLEMENT_SCALE = (SUPPLEMENT_WIDTH - 0.60) / 13.25
MAIN_FILENAME = "main_tensor_errors"
SUPPLEMENT_FILENAME = "supplement_tensor_groups"


def _paper_style():
    return mpl.rc_context({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "text.usetex": False, "font.size": 8, "font.weight": "normal",
        "axes.labelsize": 8, "axes.titlesize": 9, "axes.titleweight": "normal",
        "axes.labelweight": "normal", "axes.edgecolor": "black",
        "axes.labelcolor": "black", "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": "black", "ytick.color": "black",
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "text.color": "black", "legend.fontsize": 7.5,
        "legend.frameon": False, "figure.facecolor": "white",
        "axes.facecolor": "white", "figure.dpi": 120, "savefig.dpi": 600,
        "savefig.bbox": None, "savefig.transparent": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path",
    })


def _colors():
    return {"name": "oslo / lipari · midrange",
            "description": "Scientific Colour Maps oslo stiffness, lipari conductivity",
            "colors": [list(c) for c in ROLE_COLORS],
            "line_colors": {k: list(v) for k, v in LINE_COLORS.items()}}


def _group_id(task, i, j):
    if task["symbol"] == "K":
        return 5 if i == j else 6
    normal = 2 if task["dimension"] == "2D" else 3
    if i < normal and j < normal:
        return 0 if i == j else 1
    if i >= normal and j >= normal:
        return 2 if i == j else 4
    return 3


def _number(value, compact=False):
    if compact:
        if abs(value) < 0.05:
            return "≈0"
        return f"{value:.3g}".replace("-0.", "−.").replace("0.", ".")
    if abs(value) >= 10:
        return f"{value:.1f}"
    if abs(value) >= 1:
        return f"{value:.2f}"
    return f"{value:.3f}".replace("-0.", "−.").replace("0.", ".")


def _label_color(background):
    rgb = np.asarray(to_rgb(background))
    linear = np.where(rgb <= 0.04045, rgb / 12.92,
                      ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = float(linear @ np.array([0.2126, 0.7152, 0.0722]))
    black_contrast = (luminance + 0.05) / 0.05
    white_contrast = 1.05 / (luminance + 0.05)
    return "#000000" if black_contrast >= white_contrast else "#FFFFFF"


def _task(data, dimension, symbol):
    return next(t for t in data["tasks"]
                if t["dimension"] == dimension and t["symbol"] == symbol)


def _matrix(ax, data, task, colors):
    matrix = np.asarray(data["matrices"][task["key"]]["signed_mean"])
    n = len(matrix)
    for i in range(n):
        for j in range(n):
            color = colors["colors"][_group_id(task, i, j)]
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1,
                                   facecolor=color, edgecolor="white", linewidth=0.8))
            ax.text(j, i, _number(matrix[i, j]), ha="center", va="center",
                    fontsize=5.8 if n == 6 else 7,
                    color=_label_color(color), fontfamily="STIXGeneral")
    ax.set(xlim=(-0.57, n - 0.43), ylim=(n - 0.43, -0.57), aspect="equal")
    ax.set_xticks(range(n), task["axes"])
    ax.set_yticks(range(n), task["axes"])
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", labelsize=6.5, colors="black", pad=2, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if task["symbol"] == "C":
        split = (2 if n == 3 else 3) - 0.5
        ax.axvline(split, color="white", linewidth=0.65, alpha=0.9)
        ax.axhline(split, color="white", linewidth=0.65, alpha=0.9)
    for x in [-0.56, n - 0.44]:
        ax.plot([x, x], [-0.5, n - 0.5], color="black", linewidth=0.6, clip_on=False)
    for line in ax.lines[-2:]:
        line.set(color="black", linewidth=0.6)


def _render_main(data):
    colors = _colors()
    with _paper_style():
        width = MAIN_WIDTH
        fig, axes = plt.subplots(1, 2, figsize=(width, 2.80), sharey=True)
        fig.subplots_adjust(left=0.085 * (173.8 / 25.4) / width, right=0.985,
                            top=0.86, bottom=0.28, wspace=0.20)
        tick_labels = {"2D": ["Lab", "Augmented", "Invariant", "Parity"],
                       "3D": ["Lab", "Augmented", "Invariant", "e3nn"]}
        curves = []
        for ax, domain, material in zip(axes, ["2D", "3D"], ["c-SiC", "h-SiC"]):
            for symbol, label, marker in [("C", r"$\mathbb{C}$", "o"),
                                          ("K", r"$\mathbb{K}$", "D")]:
                task = _task(data, domain, symbol)
                values = (data["errors"].set_index("case_id")
                          .loc[task["cases"], "mean_error_pct"].to_numpy())
                ax.plot(range(4), values, label=label,
                        color=colors["line_colors"][symbol], linewidth=1.2,
                        marker=marker, markersize=4.2, markeredgecolor="white",
                        markeredgewidth=0.4)
                curves.append({"task": task["key"], "cases": task["cases"],
                               "values_pct": values.tolist()})
            ax.set(xlim=(-0.25, 3.25), ylim=(0, 1.5), yticks=[0, 0.5, 1, 1.5])
            ax.set_xticks(range(4), tick_labels[domain])
            ax.tick_params(axis="x", length=3, width=0.6, direction="in",
                           pad=12, labelsize=10)
            for label in ax.get_xticklabels():
                label.set_verticalalignment("baseline")
            ax.tick_params(axis="y", labelleft=True, pad=3, labelsize=10)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}"))
            ax.yaxis.set_minor_locator(MultipleLocator(0.25))
            ax.tick_params(axis="y", which="minor", length=1.7,
                           width=0.6, color="black")
            ax.set_title(f"{domain} {material}", pad=9, fontsize=12)
            ax.set_axisbelow(True)
            ax.grid(axis="y", which="both", color=".75", alpha=0.85, linewidth=0.45)
        axes[0].set_ylabel("Mean relative Frobenius error (%)", fontsize=11, labelpad=5)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.06),
                   bbox_transform=fig.transFigure, ncol=2, fontsize=11,
                   handlelength=1.8, handletextpad=0.5, columnspacing=1.8,
                   borderpad=0, borderaxespad=0)
        return fig, {"palette": colors, "curves": curves,
                     "error_axis_limits_pct": [0, 1.5], "tick_labels": tick_labels}


def _bars(ax, data, task, colors):
    bottom = np.zeros(4)
    entries = []
    groups = sorted(data["shares"].loc[
        data["shares"].case_id == task["cases"][0], "group_id"].unique())
    for group in groups:
        color = colors["colors"][int(group)]
        values = np.array([
            data["shares"].loc[(data["shares"].case_id == case)
                               & (data["shares"].group_id == group),
                               "mean_relative_error_share_pct"].item()
            for case in task["cases"]
        ])
        patches = ax.bar(range(4), values, bottom=bottom, width=0.84,
                         color=color, edgecolor="white", linewidth=0.35)
        for x, (case, height, start, patch) in enumerate(zip(task["cases"], values,
                                                              bottom, patches)):
            mae = data["mae"].loc[(data["mae"].case_id == case)
                                  & (data["mae"].group_id == group), "raw_mae"].item()
            mae_text = f"{mae:.2f}" if mae >= 0.1 else f"{mae:.3f}"
            text = ax.text(x, start + height / 2, f"{mae_text}\n({height:.1f}%)",
                           ha="center", va="center", fontsize=12.5,
                           linespacing=1.02, color=_label_color(color))
            record = {"task": task["key"], "case_id": case, "group_id": int(group),
                      "MAE": float(mae), "share_pct": float(height),
                      "required": bool(task["key"] == "2D_C" and group == 2)}
            entries.append((text, patch, record))
        bottom += values
    if not np.allclose(bottom, 100, atol=1e-10):
        raise ValueError(f"Mean-relative-error contribution shares do not sum to 100 for {task['key']}")
    ax.set(xlim=(-0.5, 3.5), ylim=(0, 100))
    model_labels = ["Lab", "Augmented", "Invariant",
                    "Parity" if task["dimension"] == "2D" else "e3nn"]
    ax.set_xticks(range(4), model_labels)
    ax.set_yticks([0, 50, 100])
    ax.tick_params(axis="x", labelsize=12.5, length=0, pad=4)
    ax.tick_params(axis="y", labelsize=12.5, pad=2)
    ax.set_ylabel("Mean-error share (%)", fontsize=14.5,
                  labelpad=2 * SUPPLEMENT_SCALE)
    ax.grid(False)
    return entries


def _inline_legend(fig, colors, symbol, groups, y):
    props = dict(fontfamily="STIXGeneral", fontsize=13.5, color="black")
    items = [TextArea(rf"$\mathbb{{{symbol}}}$ subgroups:", textprops=props)]
    for group in groups:
        chip = DrawingArea(14.5, 8.5, 0, 0)
        chip.add_artist(Rectangle((0, 0), 14.5, 8.5,
                                 facecolor=colors["colors"][group], edgecolor="none"))
        items.append(HPacker(children=[chip, TextArea(GROUP_LABELS[group], textprops=props)],
                             align="center", pad=0, sep=5.0))
    row = HPacker(children=items, align="center", pad=0, sep=13.0)
    box = AnchoredOffsetbox(loc="center", child=row, frameon=False,
                            bbox_to_anchor=(0.5, y / SUPPLEMENT_HEIGHT),
                            bbox_transform=fig.transFigure, pad=0, borderpad=0)
    fig.add_artist(box)
    return box


def _fit_annotations(fig, entries):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    records = []
    for text, patch, source in entries:
        record = dict(source)
        text.set_visible(True)
        original = text.get_text()
        key = (record["task"], record["case_id"], record["group_id"])
        one_line = key == E3NN_SHEAR_LABEL
        if one_line:
            text.set_text(original.replace("\n", " "))
        layout = "one line" if one_line else "two lines"
        if one_line:
            sizes = [8]
        else:
            sizes = [12.5, 11, 10, 9, 8, 7.5, 7]
            sizes += [6.5, 6]
        visible = False
        for size in sizes:
            text.set_fontsize(size)
            box = patch.get_window_extent(renderer)
            glyph = text.get_window_extent(renderer)
            visible = glyph.width + 1.0 <= box.width and glyph.height + 0.6 <= box.height
            if visible:
                break
        if not visible and not one_line:
            # The approved layout switches compact labels to one line when a
            # two-line annotation cannot fit in a short segment.
            text.set_text(original.replace("\n", " "))
            layout = "one line"
            for size in [8, 7.5, 7, 6.5, 6]:
                text.set_fontsize(size)
                box = patch.get_window_extent(renderer)
                glyph = text.get_window_extent(renderer)
                visible = glyph.width + 1.0 <= box.width and glyph.height + 0.6 <= box.height
                if visible:
                    break
        if key in HIDDEN_LABELS:
            visible = False
        if record["required"] and not visible:
            raise ValueError(f"Required 2D shear-diagonal contribution label does not fit: {record}")
        if one_line and not visible:
            raise ValueError(f"Approved one-line e3nn shear annotation does not fit: {record}")
        text.set_visible(visible)
        record.update(visible=bool(visible), font_size_pt=float(text.get_fontsize()),
                      text=text.get_text(), label_layout=layout)
        records.append(record)
    return records


def _render_supplement(data):
    colors = _colors()
    with _paper_style():
        fig = plt.figure(figsize=(SUPPLEMENT_WIDTH, SUPPLEMENT_HEIGHT))
        entries, matrices, axes_by_task = [], [], {}
        for col, domain in enumerate(["2D", "3D"]):
            origin = col * 6.7
            column_center = (origin + 3.5) * SUPPLEMENT_SCALE / SUPPLEMENT_WIDTH
            for row, symbol in enumerate(["C", "K"]):
                task = _task(data, domain, symbol)
                bottom = 6.05 if row == 0 else 1.05
                bar_height = 2.15 * SUPPLEMENT_SCALE
                center_y = bottom + bar_height / 2
                n = len(task["axes"])
                old_side = 2.2036764705882335 if n == 6 else (n + 0.14) * (1.8383205091669046 / 3.14)
                side = old_side * SUPPLEMENT_SCALE
                matrix_center = (origin + 1.65) * SUPPLEMENT_SCALE
                matrix_ax = fig.add_axes([(matrix_center - side / 2) / SUPPLEMENT_WIDTH,
                                          (center_y - side / 2) / SUPPLEMENT_HEIGHT,
                                          side / SUPPLEMENT_WIDTH, side / SUPPLEMENT_HEIGHT])
                _matrix(matrix_ax, data, task, colors)
                for text in matrix_ax.texts:
                    text.set_fontsize(9.5 if n == 6 else 11.0)
                matrix_ax.tick_params(labelsize=12.5, pad=2 * SUPPLEMENT_SCALE)
                for patch in matrix_ax.patches:
                    patch.set_linewidth(0.45 * SUPPLEMENT_SCALE)
                for line in matrix_ax.lines:
                    line.set_linewidth(line.get_linewidth() * SUPPLEMENT_SCALE)

                bar_left, bar_width = (origin + 3.35) * SUPPLEMENT_SCALE, 3.2 * SUPPLEMENT_SCALE
                bar_ax = fig.add_axes([bar_left / SUPPLEMENT_WIDTH, bottom / SUPPLEMENT_HEIGHT,
                                       bar_width / SUPPLEMENT_WIDTH, bar_height / SUPPLEMENT_HEIGHT])
                entries.extend(_bars(bar_ax, data, task, colors))
                bar_ax.tick_params(axis="both", labelsize=12.5, width=0.6 * SUPPLEMENT_SCALE)
                for spine in bar_ax.spines.values():
                    spine.set_linewidth(0.6 * SUPPLEMENT_SCALE)
                for patch in bar_ax.patches:
                    patch.set_linewidth(0.35 * SUPPLEMENT_SCALE)
                axes_by_task[task["key"]] = (matrix_ax, bar_ax)
                title_y = 9.65 if row == 0 else 4.40
                tensor_title = (r"$\mathbb{C}$ (GPa)" if symbol == "C" else
                                r"$\mathbb{K}$ ($\mathrm{W\,m^{-1}\,K^{-1}}$)")
                title = f"{domain} {'c-SiC' if col == 0 else 'h-SiC'} " + tensor_title
                fig.text((origin + 0.55) * SUPPLEMENT_SCALE / SUPPLEMENT_WIDTH,
                         title_y / SUPPLEMENT_HEIGHT,
                         f"({['a', 'b', 'c', 'd'][2 * row + col]})",
                         fontsize=16, fontweight="bold", ha="left", va="center")
                fig.text(column_center, title_y / SUPPLEMENT_HEIGHT, title,
                         fontsize=21, ha="center", va="center")
                for x, label in [(matrix_center, "FEM mean"),
                                 (bar_left + bar_width / 2, "Error contributions")]:
                    fig.text(x / SUPPLEMENT_WIDTH, (title_y - 0.43) / SUPPLEMENT_HEIGHT,
                             label, fontsize=14.5, ha="center", va="center")
                matrices.append({"task": task["key"], "axis_side_inches": side,
                                 "prior_axis_side_inches": old_side})

        legends = [_inline_legend(fig, colors, "C", range(5), 5.28),
                   _inline_legend(fig, colors, "K", [5, 6], 0.40)]
        annotations = _fit_annotations(fig, entries)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        legend_metrics = []
        for row, legend in enumerate(legends):
            box = legend.get_window_extent(renderer)
            if box.x0 <= 0 or box.x1 >= fig.bbox.width or box.y0 <= 0 or box.y1 >= fig.bbox.height:
                raise ValueError("Supplement inline legend lies outside the page")
            row_axes = [axes_by_task[k][1] for k in (["2D_C", "3D_C"] if row == 0 else ["2D_K", "3D_K"])]
            tick_bottom = min(t.get_window_extent(renderer).y0
                              for ax in row_axes for t in ax.get_xticklabels())
            gap = (tick_bottom - box.y1) / fig.dpi
            if gap <= 0.15:
                raise ValueError(f"Supplement inline legend is too close to plot labels: {gap}")
            legend_metrics.append({"symbol": "C" if row == 0 else "K", "rows": 1,
                                   "plot_label_gap_inches": gap,
                                   "bbox_inches": [v / fig.dpi for v in box.bounds]})
        return fig, {"palette": colors, "matrix_metrics": matrices,
                     "legend_metrics": legend_metrics, "labels": annotations}


def _save(fig, output_dir, filename, *, png_dpi=600):
    destination = Path(output_dir) / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    paths = {}
    for extension in ("pdf", "svg", "png"):
        path = destination / f"{filename}.{extension}"
        fig.savefig(path, facecolor="white", bbox_inches=None,
                    dpi=png_dpi if extension == "png" else 600)
        paths[extension] = path
    return paths


def render_figures(data, output_dir, *, png_dpi=600):
    """Render H main-text errors and J8 mean-error contributions.

    ``data`` is the adapter dictionary with tasks, errors, shares, mae, and
    matrices. The returned paths point to the PDF paper masters; matching SVG
    and PNG previews are written beside them.
    """
    main, _ = _render_main(data)
    supplement, _ = _render_supplement(data)
    try:
        main_paths = _save(main, output_dir, MAIN_FILENAME, png_dpi=png_dpi)
        supplement_paths = _save(supplement, output_dir, SUPPLEMENT_FILENAME, png_dpi=png_dpi)
    finally:
        plt.close(main)
        plt.close(supplement)
    return {"main": main_paths["pdf"], "supplement": supplement_paths["pdf"]}
