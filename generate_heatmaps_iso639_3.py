#!/usr/bin/env python3
"""Six heatmaps: experimental settings on x, full model identifiers on y.

Run: python generate_heatmaps_iso639_3.py
Requires: numpy, pandas, openpyxl, matplotlib.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parent

SPECS = [
    ("orr.xlsx",       "01_orr_figstep_horizontal", "ORR: FigStep", "ORR"),
    ("orr_n.xlsx",     "02_orr_direct_horizontal",  "ORR: direct input", "ORR"),
    ("off.xlsx",       "03_off_figstep_horizontal", "OFF: FigStep", "OFF"),
    ("off_n(1).xlsx",  "04_off_direct_horizontal",  "OFF: direct input", "OFF"),
    ("tlrr_text.xlsx", "05_tlrr_text_horizontal",   "TLRR: text input", "TLRR"),
    ("tlrr_img.xlsx",  "06_tlrr_image_horizontal",  "TLRR: image input", "TLRR"),
]

# Full model names taken verbatim from the original Excel files.
MODELS = [
    "claude-opus-5-5", "gemini-3.1-pro-preview", "glm-5.3-flash",
    "gpt-6.1-sol", "grok-4.7", "kimi-k3", "mimo-v2.6-pro",
    "minimax-m3", "qwen3.8-max",
]
LANGUAGES = {"en": 0, "zh": 1, "yue": 2, "zang": 3}

# ISO 639-3: https://iso639-3.sil.org/code_tables/639/data
# Only change the plotted prefix. Preserve source columns and setting suffixes.
ISO639_3 = {"en": "eng", "zh": "cmn", "yue": "yue", "zang": "bod"}

def axis_label(setting):
    lang, sep, suffix = setting.partition("_")
    return ISO639_3[lang] + sep + suffix

# Main layout and style parameters (inches and points).
CELL_WIDTH = 0.29
CELL_HEIGHT = 0.17
VALUE_FONT_SIZE = 6.6
MODEL_FONT_SIZE = 8.0
SETTING_FONT_SIZE = 7.0
SETTING_ANGLE = 55
CMAP = "YlGnBu"
MISSING_COLOR = "#e3e6eb"
GROUP_BORDER = "#678092"
VMIN, VMAX = 0, 100

def group(setting):
    tokens = setting.split("_")
    return tokens[0], "s" in tokens

def setting_key(setting):
    tokens = setting.split("_")
    lang, special = group(setting)
    modality = 0 if ("t" in tokens or "t1" in tokens) else (2 if "o" in tokens else 1)
    # Language, ordinary/special data, text/image+text/image-only,
    # then direct/FigStep/FigStep+t1.
    return LANGUAGES[lang], special, modality, "n" not in tokens, "t1" in tokens

def locate(input_dir, filename):
    direct_path = input_dir / filename
    if direct_path.is_file():
        return direct_path
    matches = list(input_dir.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {filename}; found {len(matches)}.")
    return matches[0]

def load_table(path):
    df = pd.read_excel(path, sheet_name="Sheet1", engine="openpyxl")
    df.columns = df.columns.map(lambda x: str(x).strip())
    df["model"] = df["model"].astype(str).str.strip()
    if df["model"].duplicated().any() or set(df["model"]) != set(MODELS):
        raise ValueError(f"{path.name}: model names do not match the expected list")
    df = df.set_index("model").reindex(MODELS)
    for col in df:
        converted = pd.to_numeric(df[col], errors="coerce")
        if (df[col].notna() & converted.isna()).any():
            raise ValueError(f"{path.name}: invalid numeric values in {col}")
        df[col] = converted
    values = df.to_numpy(dtype=float)
    if np.isinf(values).any() or ((values < 0) | (values > 100)).any():
        raise ValueError(f"{path.name}: rate outside the range 0–100")
    if not np.allclose(values, np.round(values, 2), equal_nan=True):
        raise ValueError(f"{path.name}: source precision exceeds two decimals")

    # Established exclusion: all Kimi Tibetan data are omitted, including
    # numeric entries in the ORR workbooks. No missing value is converted to 0.
    df.loc["kimi-k3", [c for c in df if c.startswith("zang")]] = np.nan

    # Keep original setting identifiers; order comparable groups consistently.
    return df.reindex(columns=sorted(df.columns, key=setting_key))

def format_value(value):
    return "–" if np.isnan(value) else f"{value:.2f}".rstrip("0").rstrip(".")

def contrast_color(rgba):
    def linear(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = rgba[:3]
    luma = 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b)
    return "white" if 1.05/(luma+0.05) > (luma+0.05)/0.05 else "#18242d"

def draw_heatmap(df, title, metric, output, args):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })
    cmap = matplotlib.colormaps[CMAP].copy()
    cmap.set_bad(MISSING_COLOR)
    norm = Normalize(vmin=VMIN, vmax=VMAX)

    # No transposition: model names remain rows, settings remain columns.
    data = df.to_numpy(dtype=float)
    ny, nx = data.shape
    grid_w, grid_h = nx * args.cell_width, ny * args.cell_height
    left, right = 1.61, 0.12
    bottom = 0.94
    top = 0.25 if not args.no_title else 0.10
    width, height = left + grid_w + right, bottom + grid_h + top

    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([left/width, bottom/height, grid_w/width, grid_h/height])
    mesh = ax.pcolormesh(
        np.arange(nx+1), np.arange(ny+1), np.ma.masked_invalid(data),
        cmap=cmap, norm=norm, shading="flat", edgecolors="white",
        linewidth=0.28, antialiased=True
    )
    ax.set_xlim(0, nx)
    ax.set_ylim(ny, 0)
    ax.set_xticks(np.arange(nx)+0.5, labels=[axis_label(c) for c in df.columns])
    ax.set_yticks(np.arange(ny)+0.5, labels=df.index)
    ax.tick_params(axis="both", length=0, pad=2.5)
    ax.tick_params(axis="x", labelsize=SETTING_FONT_SIZE)
    ax.tick_params(axis="y", labelsize=MODEL_FONT_SIZE)

    # X labels are rotated for tight spacing; all model names stay horizontal.
    for label in ax.get_xticklabels():
        label.set_rotation(SETTING_ANGLE)
        label.set_ha("right")
        label.set_va("top")
        label.set_rotation_mode("anchor")

    for spine in ax.spines.values():
        spine.set_visible(False)

    for j in range(1, nx):
        if group(df.columns[j]) != group(df.columns[j-1]):
            ax.axvline(j, color=GROUP_BORDER, linewidth=0.85, zorder=3)

    for i in range(ny):
        for j in range(nx):
            value = data[i, j]
            color = "#687483" if np.isnan(value) else contrast_color(cmap(norm(value)))
            ax.text(j+0.5, i+0.5, format_value(value), ha="center", va="center",
                    color=color, fontsize=args.value_font_size, zorder=4)

    if not args.no_title:
        fig.text((left+grid_w/2)/width, 1-0.04/height,
                 title, ha="center", va="top", fontsize=9.6, fontweight="semibold")

    # Compact horizontal colorbar, centered below setting labels.
    cb_width = min(2.15, grid_w*0.8)
    cb_left = left + (grid_w-cb_width)/2
    cb_y, cb_height = 0.29, 0.075
    cax = fig.add_axes([cb_left/width, cb_y/height, cb_width/width, cb_height/height])
    cbar = fig.colorbar(mesh, cax=cax, orientation="horizontal",
                        ticks=[0, 25, 50, 75, 100])
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=6.8, length=2, pad=1.3, width=0.5)
    cbar.set_label(f"{metric} (%)   |   – = missing / excluded", fontsize=6.8,
                   labelpad=1.5)

    # Ensure the area of each cell and the margins stay fixed on export.
    output.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        fig.savefig(output.with_suffix(ext), dpi=args.dpi)
    plt.close(fig)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=ROOT/"inputs")
    p.add_argument("--output-dir", type=Path, default=ROOT/"heatmaps")
    p.add_argument("--cell-width", type=float, default=CELL_WIDTH)
    p.add_argument("--cell-height", type=float, default=CELL_HEIGHT)
    p.add_argument("--value-font-size", type=float, default=VALUE_FONT_SIZE)
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--no-title", action="store_true")
    args = p.parse_args()
    if not args.input_dir.exists() and args.input_dir == ROOT/"inputs":
        args.input_dir = ROOT
    if min(args.cell_width, args.cell_height, args.value_font_size, args.dpi) <= 0:
        p.error("Sizes and DPI must be positive.")
    for file, stem, title, metric in SPECS:
        df = load_table(locate(args.input_dir, file))
        draw_heatmap(df, title, metric, args.output_dir/stem, args)
        print(f"{file}: {df.shape[0]} models × {df.shape[1]} settings; "
              f"{df.isna().sum().sum()} missing/excluded.")

if __name__ == "__main__":
    main()
