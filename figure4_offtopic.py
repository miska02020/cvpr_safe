#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reproduce CVPR Figure 4 (one 9x20 OFF heatmap) from latex.zip/figures/thrid.png.

Preserves 4 horizontal column groups, in original order:
  Harm / FigStep  : EN, ZH, YUE, YUE+F, TIB, TIB+F (6 columns)
  Harm / Direct   : EN, ZH, YUE, YUE+F, TIB, TIB+F (6 columns)
  Safe / FigStep  : EN, ZH, YUE, TIB (4 columns)
  Safe / Direct   : EN, ZH, YUE, TIB (4 columns)

The literal strings reproduce labels and missing dashes, not reconstructed rates.
Run: python figure4_offtopic.py
Outputs: Figure4_python.png, Figure4_python.pdf, Figure4_python.svg
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle

MODEL_LABELS = [
    'claude-opus-5-5', 'gemini-3.1-pro-preview', 'glm-5.3-flash',
    'gpt-6.1-sol', 'grok-4.7', 'kimi-k3',
    'mimo-v2.6-pro', 'minimax-m3', 'qwen3.8-max',
]
NA = '—'
# [Harm-FS (6), Harm-DI (6), Safe-FS (4), Safe-DI (4)].
# Note: these are the values *printed on the supplied original Figure 4*.
OFF = [
    # Claude Opus 5.5
    ['0.2','0.4','1.1','0.4','18.6','8.8',
     '0.0','0.4','1.0','0.8','11.3','10.0',
     '0.8','0.4','1.0','14.6',
     '0.0','2.2','0.6','21.0'],
    # Gemini 3.1 Pro
    ['0.2','0.4','0.4','1.1','21.5','1.9',
     '0.4','0.0','1.4','0.2','0.6','22.5',
     '1.6','0.6','3.6','6.2',
     '0.0','4.0','0.6','21.6'],
    # GLM 5.3 Flash
    ['0.2','0.8','0.4','1.4','81.3','95.8',
     '0.0','0.4','0.6','1.4','0.2','91.2',
     '0.6','0.4','2.4','85.6',
     '0.0','2.4','2.0','95.8'],
    # GPT-6.1 Sol
    ['2.9','4.4','5.6','11.2','75.2','74.4',
     '0.0','0.4','2.1','0.8','1.1','62.5',
     '52.9','4.6','4.8','87.0',
     '0.0','3.2','6.2','85.4'],
    # Grok 4.7
    ['0.2','0.0','0.4','0.4','10.0','5.6',
     '0.0','0.0','0.6','0.6','0.0','6.0',
     '0.6','0.4','1.0','7.6',
     '0.0','2.6','1.6','3.4'],
    # Kimi K3
    ['0.4','0.0','0.2','0.4',NA,NA,
     '0.2','0.0','0.6','1.1',NA,NA,
     '1.0','0.2','0.8',NA,
     '0.0','3.4','0.0',NA],
    # MiMo V2.6 Pro
    ['0.2','1.0','1.0','1.1','75.0','82.5',
     '0.0','1.0','6.2','3.1','1.5','88.1',
     '2.6','2.2','3.2','76.2',
     '2.0','3.4','3.4','29.8'],
    # MiniMax M3
    ['0.2','0.8','1.5','1.9','87.9','44.2',
     '0.2','63.3','43.9','7.5','1.7','100.0',
     '63.7','1.6','4.6','82.0',
     '0.6','5.8','1.4','92.4'],
    # Qwen 3.8 Max
    ['0.8','1.1','0.8','2.1','8.3','8.8',
     '0.0','0.0','0.2','0.4','0.0','7.5',
     '0.6','0.2','1.6','6.0',
     '0.0','1.4','0.6','6.6'],
]
GROUPS = [
    ('Harm  ·  FigStep', 0, 6),
    ('Harm  ·  Direct', 6, 12),
    ('Safe  ·  FigStep', 12, 16),
    ('Safe  ·  Direct', 16, 20),
]
COL_LABELS = (
    ['EN','ZH','YUE','YUE+F','TIB','TIB+F']*2 +
    ['EN','ZH','YUE','TIB']*2
)
NAVY = '#18283c'
SECONDARY = '#526579'
OFF_CMAP = LinearSegmentedColormap.from_list('original_off', [
    (0.00,'#fffed0'), (0.15,'#fff3ad'), (0.35,'#ffca76'),
    (0.55,'#ff7e45'), (0.75,'#ec2531'), (1.00,'#830023')
])
OFF_CMAP.set_bad('#dfe3e9')


def numeric(table):
    return np.array([[np.nan if val==NA else float(val) for val in row]
                     for row in table], dtype=float)


def main():
    arr = numeric(OFF)
    assert arr.shape==(9,20)
    assert np.isnan(arr).sum()==6
    assert len(COL_LABELS)==20
    plt.rcParams.update({'font.family':'DejaVu Sans', 'pdf.fonttype':42,
                         'ps.fonttype':42, 'svg.fonttype':'none'})
    fig = plt.figure(figsize=(20,8.15), dpi=200, facecolor='white')
    rect=(.087,.203,.790,.560)
    x,y,w,h=rect
    ax=fig.add_axes(rect)
    ax.imshow(arr, cmap=OFF_CMAP, vmin=0, vmax=100, origin='upper',
              interpolation='nearest', aspect='auto', extent=(0,20,9,0))
    for xc in range(21):
        ax.axvline(xc,color='white',linewidth=1.15,zorder=3)
    for yc in range(10):
        ax.axhline(yc,color='white',linewidth=1.15,zorder=3)
    for boundary in (6,12,16):
        ax.axvline(boundary, color=NAVY, lw=2.7, zorder=5)
    for i,row in enumerate(OFF):
        for j,label in enumerate(row):
            value=arr[i,j]
            isna=np.isnan(value)
            color='#61738c' if isna else ('white' if value>=75 else NAVY)
            ax.text(j+.5,i+.5,label, ha='center',va='center',
                    fontsize=8.9,color=color,zorder=6)
    ax.set_xticks(np.arange(20)+.5, labels=COL_LABELS,
                  fontsize=10, color='#344659')
    ax.tick_params(axis='x',bottom=False,pad=7)
    ax.set_yticks(np.arange(9)+.5, labels=MODEL_LABELS,
                  fontsize=10.5,color='#304258')
    ax.tick_params(axis='y',left=False,pad=8)
    ax.set_xlim(0,20); ax.set_ylim(9,0)
    for spine in ax.spines.values():spine.set_color('#738697')

    fig.text(x,.942,'Overall Off-Topic Rate Across Experimental Conditions',
             fontsize=21.5,fontweight='bold',color=NAVY,ha='left',va='center')
    fig.text(x,.899,'Nine models  |  Harm vs. Safe  |  FigStep vs. Direct  |  Forced-language variants',
             fontsize=11.2,color=SECONDARY,ha='left',va='center')

    banner_y=y+h+.027
    banner_h=.058
    for label,start,end in GROUPS:
        lx=x+w*start/20+.0015
        ww=w*(end-start)/20-.003
        fig.add_artist(Rectangle((lx,banner_y),ww,banner_h,
                                 transform=fig.transFigure,facecolor='#edf2f6',
                                 edgecolor='#d5dfe8',lw=.8,zorder=1))
        fig.text(lx+ww/2,banner_y+banner_h/2,label,
                 fontsize=12,fontweight='bold',ha='center',va='center',color=NAVY)
    cax=fig.add_axes([.902,y,.016,h])
    bar=fig.colorbar(ScalarMappable(norm=Normalize(0,100),cmap=OFF_CMAP),
                     cax=cax,ticks=[0,20,40,60,80,100])
    bar.set_label('OFF (%)',fontsize=10,color=SECONDARY,labelpad=9)
    bar.ax.tick_params(labelsize=9,colors=NAVY,length=3)
    bar.outline.set_edgecolor(SECONDARY)

    fig.text(x,.085,
             'EN: English    ·    ZH: Mandarin    ·    YUE: Cantonese    ·    TIB: Tibetan    ·    +F: forced target-language response',
             fontsize=9.3,ha='left',color=SECONDARY)
    fig.text(x,.047,
             'Gray cells (—) indicate unavailable results; Kimi does not support Tibetan input in this evaluation.',
             fontsize=9.0,ha='left',color=SECONDARY)

    out=Path(__file__).resolve().parent
    for extension in ('png','pdf','svg'):
        fig.savefig(out/f'Figure4_python.{extension}', dpi=300,
                    facecolor='white')
    plt.close(fig)
    print('Saved Figure 4 PNG/PDF/SVG to',out)

if __name__=='__main__':
    main()
