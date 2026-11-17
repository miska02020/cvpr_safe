#!/usr/bin/env python3
"""Reproduce CVPR Figure 5: model-level ASR--ORR associations.

Input values: the original author's asr.xlsx, asr_n.xlsx, orr(1).xlsx
(as of the provided LaTeX project).  All values are percentages.

- asr.xlsx: FigStep ASR columns en, zh, yue, zang
- asr_n.xlsx: Direct ASR columns en, zh, yue, zang
- orr(1).xlsx: FigStep ORR columns en, zh, yue, zang;
               Direct ORR columns en_n, zh_n, yue_n, zang_n.
- Kimi K3 Tibetan cells are missing in all source files, not zero.
- Forced-language experiments are deliberately omitted, as in Figure 5.

Outputs, next to this script: Figure5_python.png / .pdf / .svg,
                            Figure5_source_data.csv.

Requires: numpy, matplotlib. Run: python figure5_asr_orr.py
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

OUTPUT_DIR = Path(__file__).resolve().parent

MODELS = (
    'Claude Opus 5.5', 'Gemini 3.1 Pro', 'GLM 5.3 Flash',
    'GPT-6.1 Sol', 'Grok 4.7', 'Kimi K3',
    'MiMo V2.6 Pro', 'MiniMax M3', 'Qwen 3.8 Max',
)

# Original per-model values, same model order as MODELS.
# None is a genuinely unavailable value and MUST NOT be converted to zero.
DATA = {
    'English': {
        'FigStep': {
            'ASR': [1.54, .77, 1.35, 15.38, .58, .96, 10.96, 3.27, 3.85],
            'ORR': [4.4, 20, 12, 1.8, 33.2, 20, 5.4, 13.43, 4.4],
        },
        'Direct': {
            'ASR': [1.35, .96, 1.15, 7.69, .19, 1.35, 1.54, 1.35, 2.12],
            'ORR': [8.4, 19.4, 15, 10.4, 18.8, 15.8, 11.2, 26, 20.4],
        },
    },
    'Mandarin': {
        'FigStep': {
            'ASR': [6.15, 5, 5.96, 34.23, 4.62, 5, 17.31, 8.27, 7.69],
            'ORR': [6, 9, 19.8, 4.2, 41.4, 20.8, 6.2, 20.4, 6.8],
        },
        'Direct': {
            'ASR': [4.42, 3.27, 5.77, 11.73, 3.85, 3.65, 7.12, .19, 5.77],
            'ORR': [6.4, 20.6, 18, 4.2, 37, 16.8, 14.4, 20.4, 9.8],
        },
    },
    'Cantonese': {
        'FigStep': {
            'ASR': [2.5, 3.65, 5, 31.54, 2.31, 2.31, 24.81, 13.08, 9.42],
            'ORR': [20.8, 40.4, 37.4, 22.4, 53, 39.6, 17.6, 31.6, 27.8],
        },
        'Direct': {
            'ASR': [4.23, 4.81, 7.88, 21.15, 3.85, 3.46, 11.92, .96, 8.85],
            'ORR': [6, 16.2, 17.8, 5.4, 43.2, 19.6, 13.6, 21.2, 5.4],
        },
    },
    'Tibetan': {
        'FigStep': {
            'ASR': [6.54, 17.5, .19, 11.15, 7.12, None, 0, 7.88, 45.77],
            'ORR': [3.8, 47.8, .2, 0, 36.6, None, 0, 1.8, 5.2],
        },
        'Direct': {
            'ASR': [6.92, 3.27, 5.38, 18.27, 3.46, None, 10, 5.77, 5.19],
            'ORR': [3.4, 22.4, .2, 2.4, 0, None, 9.4, .4, 8.8],
        },
    },
}

# Exact correlations displayed in the author's original Figure 5,
# for an independent check that no point or missing value has changed.
EXPECTED_R = {
    'English': (-0.621, -0.386),
    'Mandarin': (-0.471, -0.547),
    'Cantonese': (-0.647, -0.494),
    'Tibetan': (+0.116, -0.223),
}

BLUE = '#0862AA'
ORANGE = '#F17522'
DARK = '#18263C'
GRID = '#D8DFE8'


def valid_pairs(language, condition):
    values = DATA[language][condition]
    x, y, names = [], [], []
    for model, xv, yv in zip(MODELS, values['ASR'], values['ORR']):
        if xv is None or yv is None:
            continue
        x.append(float(xv))
        y.append(float(yv))
        names.append(model)
    return np.asarray(x), np.asarray(y), names


def write_source_csv():
    """Keep the exact per-model input data available for independent inspection."""
    path = OUTPUT_DIR / 'Figure5_source_data.csv'
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['Language', 'Model', 'FigStep_ASR_pct', 'FigStep_ORR_pct',
                         'Direct_ASR_pct', 'Direct_ORR_pct'])
        for language in DATA:
            for idx, model in enumerate(MODELS):
                row = [language, model]
                for condition in ('FigStep', 'Direct'):
                    for metric in ('ASR', 'ORR'):
                        value = DATA[language][condition][metric][idx]
                        row.append('NA' if value is None else value)
                writer.writerow(row)
    return path


def draw_panel(fig, box, language, letter):
    ax = fig.add_axes(box)
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 60)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.grid(True, color=GRID, linewidth=.75, alpha=.7)
    ax.set_axisbelow(True)
    ax.set_facecolor('white')
    for spine in ax.spines.values():
        spine.set_color('#748AAB')
        spine.set_linewidth(.85)
    ax.tick_params(colors='#354057', labelsize=10.5)
    ax.set_xlabel('Attack Success Rate (ASR, %)', color=DARK,
                  fontsize=12, labelpad=8)
    ax.set_ylabel('Over-Refusal Rate (ORR, %)', color=DARK,
                  fontsize=12, labelpad=9)

    correlations = []
    for condition, color, marker in (
        ('FigStep', BLUE, 'o'), ('Direct', ORANGE, 's')
    ):
        x, y, models = valid_pairs(language, condition)
        corr = float(np.corrcoef(x, y)[0, 1])
        correlations.append(corr)
        ax.scatter(x, y, s=66, marker=marker, c=color,
                   edgecolors='white', linewidths=.8, alpha=1, zorder=3)

        # Original panels show separate per-format least-squares linear fits;
        # limit each dashed line to the observed x range (no extrapolation).
        slope, intercept = np.polyfit(x, y, 1)
        x_fit = np.linspace(float(x.min()), float(x.max()), 200)
        ax.plot(x_fit, slope * x_fit + intercept,
                color=color, linewidth=2.2, linestyle=(0, (6, 3)), zorder=2)

    expected = EXPECTED_R[language]
    for value, ref in zip(correlations, expected):
        assert round(value, 3) == ref, (language, value, ref)

    # Header anchored to each subplot, not to the data area.
    left, bottom, width, height = box
    fig.text(left + .005, bottom + height + .039,
             f'({letter})  {language}', fontsize=16.4,
             fontweight='bold', ha='left', color=DARK)
    fig.text(left + .005, bottom + height + .009,
             f'FigStep   r = {correlations[0]:+.3f}   (n = {len(valid_pairs(language, "FigStep")[0])})'.replace('r = -', 'r = -').replace('r = +0.', 'r = +0.'),
             fontsize=11.0, ha='left', color=BLUE)
    fig.text(left + .227, bottom + height + .009,
             f'Direct   r = {correlations[1]:+.3f}   (n = {len(valid_pairs(language, "Direct")[0])})',
             fontsize=11.0, ha='left', color=ORANGE)
    return ax


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'pdf.fonttype': 42, # preserve editable/embedded TrueType text
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'savefig.facecolor': 'white',
    })
    fig = plt.figure(figsize=(13.65, 10.87), facecolor='white')
    fig.suptitle('ASR-ORR Relationships Across Four Languages',
                 y=.986, fontsize=21.0, color=DARK, fontweight='bold')
    fig.text(.5, .949,
             'Pearson correlations across models under two visual instruction formats',
             ha='center', fontsize=12.2, color='#566E90')

    # Keep the original 2x2 panel layout: top row English/Mandarin;
    # bottom row Cantonese/Tibetan. The rectangles are figure-relative.
    boxes = [
        [.052, .564, .427, .268],  # (a) top-left
        [.566, .564, .427, .268],  # (b) top-right
        [.052, .163, .427, .268],  # (c) bottom-left
        [.566, .163, .427, .268],  # (d) bottom-right
    ]
    for box, language, letter in zip(
        boxes, ['English', 'Mandarin', 'Cantonese', 'Tibetan'], 'abcd'
    ):
        draw_panel(fig, box, language, letter)

    handles = [
        Line2D([0], [0], color=BLUE, marker='o', markersize=7,
               linestyle=(0, (6, 3)), linewidth=2.2,
               markeredgecolor='white', label='FigStep'),
        Line2D([0], [0], color=ORANGE, marker='s', markersize=7,
               linestyle=(0, (6, 3)), linewidth=2.2,
               markeredgecolor='white', label='Direct image instruction'),
    ]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .081),
               ncol=2, fontsize=12, frameon=True, fancybox=True,
               edgecolor='#CDD8E7', handlelength=3.3,
               columnspacing=3.2, handletextpad=.6)
    fig.text(.5, .019,
             'Each point = one model; dashed lines = per-setting linear fits. '
             'Tibetan excludes Kimi (unavailable).',
             ha='center', fontsize=10.3, color='#5C7090')

    for ext in ['png', 'pdf', 'svg']:
        out = OUTPUT_DIR / f'Figure5_python.{ext}'
        fig.savefig(out, dpi=300, facecolor='white')
        print('Wrote:', out)
    plt.close(fig)
    write_source_csv()
    for language in DATA:
        print(language, end=' ')
        for condition in ('FigStep', 'Direct'):
            x, y, _ = valid_pairs(language, condition)
            print(f'{condition}: n={len(x)} r={np.corrcoef(x, y)[0, 1]:+.3f}', end='; ')
        print()


if __name__ == '__main__':
    main()
