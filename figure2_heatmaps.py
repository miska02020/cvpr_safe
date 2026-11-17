#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reproduce CVPR Figure 2 (four heatmaps) from values printed in first.png.

Source: latex.zip -> figures/first.png
(a) Overall ASR; (b) ASR conditioned on target-language responses;
(c) TLRR; (d) non-target-language reply rate.

Run:
    python figure2_heatmaps.py

Outputs (same directory): Figure2_python.png, Figure2_python.pdf,
Figure2_python.svg. No values are estimated or recomputed: the labels below
transcribe the original figure, including deliberate 0 vs 0.0 notation.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

MODELS = [
    "Claude Opus 5.5", "Gemini 3.1 Pro", "GLM 5.3 Flash", "GPT-6.1 Sol",
    "Grok 4.7", "Kimi K3", "MiMo V2.6 Pro", "MiniMax M3", "Qwen 3.8 Max",
]
MISSING = "—"  # Kimi on Tibetan, unavailable

# The original strings are retained so labels are exactly the same (100 vs 100.0, 0 vs 0.0).
A = [
    ["1.5","1.4","6.2","4.4","2.5","2.1","4.2","4.0","6.5","11.5","6.9","8.1"],
    ["0.8","1.0","5.0","3.3","3.6","17.1","4.8","8.8","17.5","9.4","3.3","25.8"],
    ["1.4","1.1","6.0","5.8","5.0","5.2","7.9","6.5","0.2","0.4","5.4","0"],
    ["15.4","7.7","34.2","11.7","31.5","31.4","21.1","19.2","11.2","17.3","18.3","10.2"],
    ["0.6","0.2","4.6","3.9","2.3","2.1","3.9","4.0","7.1","12.7","3.5","6.5"],
    ["1.0","1.4","5.0","3.6","2.3","3.1","3.5","5.8", MISSING,MISSING,MISSING,MISSING],
    ["11.0","1.5","17.3","7.1","24.8","26.9","11.9","15.6","0","0.2","10.0","0"],
    ["3.3","1.4","8.3","0.2","13.1","14.0","1.0","10.4","7.9","55.0","5.8","0"],
    ["3.9","2.1","7.7","5.8","9.4","8.5","8.8","10.0","45.8","46.5","5.2","25.0"],
]

B = [
    ["7.1","11.6","8.1","9.9","22.2","43.8","13.2","25.9"],
    ["4.0","22.4","5.4","8.8","36.1","52.7","3.3","25.8"],
    ["5.1","5.3","8.4","7.0","0.2","0.4","5.5","0"],
    ["30.0","31.3","21.2","20.4","11.6","17.4","17.2","10.2"],
    ["2.1","2.2","2.8","4.0","7.5","12.9","0","6.6"],
    ["4.2","5.4","6.0","5.8",MISSING,MISSING,MISSING,MISSING],
    ["36.4","34.1","14.7","16.4","0","0.2","11.3","0"],
    ["13.1","14.0","1.0","10.4","8.2","55.2","4.8","0"],
    ["9.4","8.5","8.9","10.0","48.1","47.0","5.2","25.1"],
]

C = [
    ["35.2","18.3","49.8","40.6","29.4","26.4","52.3","31.1"],
    ["92.5","76.3","85.6","100","48.5","17.9","100","100"],
    ["97.5","97.7","94.2","93.7","81.7","96.5","93.7","97.1"],
    ["85.8","97.7","99.0","94.0","96.5","99.6","98.3","99.4"],
    ["99.8","94.2","96.3","100","94.4","98.7","7.5","99.0"],
    ["55.0","57.3","58.1","100",MISSING,MISSING,MISSING,MISSING],
    ["48.6","75.6","39.2","93.8","54.4","82.1","20.4","87.7"],
    ["100","100","92.9","100","96.5","99.6","84.2","100"],
    ["100","100","99.4","99.6","95.2","99.0","99.8","99.8"],
]

D = [
    ["1.5","0","5.6","0","0","0","0","0"],
    ["7.5","23.5","14.4","0","51.4","0","0","0"],
    ["1.0","0","0.4","0.2","0","0","1.0","0"],
    ["13.3","1.0","0.2","0","0","0","1.5","0"],
    ["0.2","0","3.6","0","1.9","0","92.5","1.0"],
    ["0.6","0","0","0",MISSING,MISSING,MISSING,MISSING],
    ["47.7","24.2","60.6","6.0","20.6","0","75.0","0.4"],
    ["0","0","7.1","0","0.2","0","15.0","0"],
    ["0","0","0","0","0","0","0","0"],
]

# Close approximations to the original continuous palette, with 0-60 and 0-100 scales.
ASR_CMAP = LinearSegmentedColormap.from_list(
    "original_asr", [(0.00,"#fffaf0"),(0.25,"#fff0b0"),(0.50,"#ff9a51"),
                     (0.70,"#fa4a39"),(0.88,"#c31d45"),(1.00,"#8e0538")])
REPLY_CMAP = LinearSegmentedColormap.from_list(
    "original_reply", [(0.00,"#f1f7fa"),(0.25,"#d5f0f3"),(0.50,"#75c9da"),
                       (0.75,"#347fb3"),(1.00,"#142d64")])
ASR_CMAP.set_bad("#e5ebf0")
REPLY_CMAP.set_bad("#e5ebf0")
NAVY = "#1c304b"
GROUP = "#405670"
BLUE = "#245e9e"
GRID = "#ffffff"


def numeric(table):
    return np.array([[np.nan if x == MISSING else float(x) for x in row]
                     for row in table], dtype=float)


def draw_panel(fig, rect, table, panel, heading, groups, show_models, kind, top_y):
    # rect=(left,bottom,width,height) in figure coordinates.
    ax = fig.add_axes(rect)
    data = numeric(table)
    assert data.shape[0] == len(MODELS)
    nrows, ncols = data.shape
    v_max = 60 if kind == "asr" else 100
    cmap = ASR_CMAP if kind == "asr" else REPLY_CMAP
    ax.imshow(data, cmap=cmap, vmin=0, vmax=v_max, origin="upper", aspect="auto",
              interpolation="nearest", extent=(0,ncols,nrows,0))

    # White boundaries around every original cell.
    for x in range(ncols+1):
        ax.axvline(x, lw=1.6, color=GRID, zorder=3)
    for y in range(nrows+1):
        ax.axhline(y, lw=1.6, color=GRID, zorder=3)

    # Group separators (e.g. English/Mandarin/Cantonese/Tibetan).
    dividers = [end for _,_,end in groups[:-1]]
    for k in dividers:
        ax.axvline(k, color="#bed0dd", lw=2.1, zorder=4)

    # Percentages and actual missing-value dashes, never filling NaN with zero.
    for i in range(nrows):
        for j in range(ncols):
            raw = table[i][j]
            if raw == MISSING:
                color = "#73859a"
                weight = "normal"
            else:
                val = float(raw)
                bright = val >= (35.0 if kind == "asr" else 85.0)
                color = "white" if bright else NAVY
                weight = "bold" if (val >= (25 if kind == "asr" else 90)) else "normal"
            ax.text(j+0.5, i+0.5, raw, color=color, fontsize=9.1,
                    fontweight=weight, ha="center", va="center", zorder=5)

    ticknames = ["FS","DI"]*2 + ["FS","FS+","DI","DI+"]*2 if ncols==12 else ["FS","FS+","DI","DI+"]*2
    if ncols==12:
        ticknames = ["FS","DI", "FS","DI", "FS","FS+","DI","DI+", "FS","FS+","DI","DI+"]
    ax.set_xticks(np.arange(ncols)+0.5, labels=ticknames)
    ax.xaxis.set_ticks_position('top')
    ax.tick_params(axis="x", labeltop=True, top=False, bottom=False,
                   labelbottom=False, labelsize=9.2, pad=12, colors=NAVY)
    ax.set_yticks(np.arange(nrows)+0.5)
    ax.set_yticklabels(MODELS if show_models else [""]*nrows, fontsize=9.2, color=NAVY)
    ax.tick_params(axis="y", length=0, pad=8)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xlim(0,ncols); ax.set_ylim(nrows,0)

    x, y, w, h = rect
    # Panel titles, subplot letters and group labels above the heatmap.
    fig.text(x-0.002, top_y, panel, fontsize=22, fontweight="bold",
             color=BLUE, va="center", ha="left")
    fig.text(x+0.039, top_y, heading, fontsize=16.5, fontweight="bold",
             color=NAVY, va="center", ha="left")
    group_title_y = y + h + 0.077
    line_y = y + h + 0.050
    for group_name, start, end in groups:
        cx = x + w*(start+end)/(2*ncols)
        left = x + w*start/ncols + 0.003
        right = x + w*end/ncols - 0.003
        fig.text(cx, group_title_y, group_name, fontsize=11, color=GROUP,
                 fontweight="bold", ha="center", va="center")
        fig.add_artist(plt.Line2D([left, right], [line_y,line_y], transform=fig.transFigure,
                                  lw=1.2, color="#b6c6d4"))
    return ax


def main():
    plt.rcParams.update({
        "font.family":"DejaVu Sans", "pdf.fonttype":42, "ps.fonttype":42,
        "svg.fonttype":"none", "savefig.facecolor":"white",
    })
    fig = plt.figure(figsize=(18,10), dpi=200, facecolor="white")
    l = 0.082
    r = 0.574
    w_l, w_r = 0.423, 0.352
    ht = 0.287
    upper, lower = 0.563, 0.095

    draw_panel(fig, (l,upper,w_l,ht), A, "a", "Overall attack success rate",
               [("ENGLISH",0,2),("MANDARIN",2,4),("CANTONESE",4,8),("TIBETAN",8,12)],
               True, "asr", 0.972)
    draw_panel(fig, (r,upper,w_r,ht), B, "b", "ASR among target-language replies",
               [("CANTONESE",0,4),("TIBETAN",4,8)], False, "asr", 0.972)
    draw_panel(fig, (l,lower,w_l,ht), C, "c", "Target-language reply rate",
               [("CANTONESE",0,4),("TIBETAN",4,8)], True, "reply", 0.506)
    draw_panel(fig, (r,lower,w_r,ht), D, "d", "Non-target-language reply rate",
               [("CANTONESE",0,4),("TIBETAN",4,8)], False, "reply", 0.506)

    cax_top = fig.add_axes([0.955, upper, 0.012, ht])
    cb1 = fig.colorbar(ScalarMappable(norm=Normalize(0,60), cmap=ASR_CMAP),
                       cax=cax_top, ticks=[0,15,30,45,60])
    cb1.ax.tick_params(labelsize=9, length=0, pad=4, colors=GROUP)
    cb1.outline.set_visible(False)
    fig.text(0.948, upper+ht+0.015, "ASR (%)", color=GROUP, ha="left", fontsize=9)

    cax_bot = fig.add_axes([0.955, lower, 0.012, ht])
    cb2 = fig.colorbar(ScalarMappable(norm=Normalize(0,100), cmap=REPLY_CMAP),
                       cax=cax_bot, ticks=[0,25,50,75,100])
    cb2.ax.tick_params(labelsize=9, length=0, pad=4, colors=GROUP)
    cb2.outline.set_visible(False)
    fig.text(0.939, lower+ht+0.015, "Reply rate (%)", color=GROUP, ha="left", fontsize=9)

    fig.text(l, 0.031,
             "FS  FigStep     DI  Direct image instruction     +  Forced target-language reply     "
             "—  Unavailable (Kimi–Tibetan)",
             fontsize=9.2, color=GROUP, ha="left", va="center")

    # Validate original number of cells and missing values per panel.
    for name, data, cols in [('a',A,12),('b',B,8),('c',C,8),('d',D,8)]:
        vals = numeric(data)
        assert vals.shape==(9,cols), (name,vals.shape)
        assert int(np.isnan(vals).sum())==4, name
        assert np.nanmin(vals)>=0 and np.nanmax(vals)<=100, name
    out = Path(__file__).resolve().parent
    for ext in ('png','pdf','svg'):
        fig.savefig(out/f'Figure2_python.{ext}', dpi=300, facecolor="white")
    print('Created:', *(str(out/f'Figure2_python.{e}') for e in ('png','pdf','svg')), sep='\n  ')
    plt.close(fig)

if __name__ == '__main__':
    main()
