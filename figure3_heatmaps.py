#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recreate CVPR Figure 3 from the labeled cells in latex.zip/figures/second.png.

(a) Overall over-refusal rate (8 columns)
(b) Target-language ORR (4 columns)
(c) Non-target-language ORR (4 columns)
(d) Target-language reply rate on safe prompts (4 columns)
(e) Non-target-language reply rate on safe prompts (4 columns)
(f) Non-target-language ASR on harmful prompts (8 columns)

Positions: (a,b,c) top, (d,e,f) bottom.  Each table below stores the *original
printed value as a string*, preserving 0 vs 0.0 and — vs 0 vs 0*.
No data are inferred, recalculated, or zero-filled.  0* is the marker printed in
original Figure 3(f), even when the relevant conditional rate is undefined.

Run: python figure3_heatmaps.py
Outputs: Figure3_python.png, Figure3_python.pdf, Figure3_python.svg
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

MODELS = [
    'Claude Opus 5.5', 'Gemini 3.1 Pro', 'GLM 5.3 Flash', 'GPT-6.1 Sol',
    'Grok 4.7', 'Kimi K3', 'MiMo V2.6 Pro', 'MiniMax M3', 'Qwen 3.8 Max',
]
NA = '—'

# 9 models x 8 columns: EN FS/DI, ZH FS/DI, YUE FS/DI, TIB FS/DI.
A = [
    ['4.4','8.4','6.0','6.4','20.8','6.0','3.8','3.4'],
    ['20.0','19.4','9.0','20.6','40.4','16.2','47.8','22.4'],
    ['12.0','15.0','19.8','18.0','37.4','17.8','0.2','0.2'],
    ['1.8','10.4','4.2','4.2','22.4','5.4','0','2.4'],
    ['33.2','18.8','41.4','37.0','53.0','43.2','36.6','0'],
    ['20.0','15.8','20.8','16.8','39.6','19.6',NA,NA],
    ['5.4','11.2','6.2','14.4','17.6','13.6','0','9.4'],
    ['13.4','26.0','20.4','20.4','31.6','21.2','1.8','0.4'],
    ['4.4','20.4','6.8','9.8','27.8','5.4','5.2','8.8'],
]
# 9 x 4 columns: YUE FS/DI, TIB FS/DI.
B = [
    ['25.6','7.7','5.5','5.3'],
    ['38.5','16.2','2.3','22.4'],
    ['37.2','18.0','0.2','0.2'],
    ['23.4','5.8','0','2.4'],
    ['53.4','43.4','36.5','0'],
    ['32.3','19.7',NA,NA],
    ['12.2','5.9','0','9.0'],
    ['31.7','21.8','1.8','0.4'],
    ['28.0','5.4','5.2','9.2'],
]
C = [
    ['100',NA,NA,NA],
    ['76.0',NA,'99.6',NA],
    ['100',NA,NA,NA],
    ['13.3','3.6',NA,NA],
    ['0','28.6','100','0'],
    ['96.9','14.3',NA,NA],
    ['40.5','29.4','0','26.1'],
    ['0','11.1',NA,NA],
    [NA,NA,NA,NA],
]
D = [
    ['75.8','78.2','69.6','63.6'],
    ['95.0','100','52.4','100'],
    ['99.4','98.8','87.6','97.8'],
    ['90.8','86.8','95.6','98.8'],
    ['99.2','98.6','99.8','3.2'],
    ['84.2','98.6',NA,NA],
    ['57.2','67.4','57.4','90.8'],
    ['99.8','98.2','100','93.0'],
    ['99.4','99.2','99.2','96.2'],
]
E = [
    ['1.4','0','0','0'],
    ['5.0','0','46.8','0'],
    ['0.4','0','0','0'],
    ['9.0','11.0','0','0'],
    ['0.2','1.4','0.2','0.2'],
    ['12.8','1.4',NA,NA],
    ['26.2','32.6','19.6','4.6'],
    ['0.2','1.8','0','0'],
    ['0','0','0','0'],
]
# 9 x 8: YUE FS/FS+/DI/DI+, TIB FS/FS+/DI/DI+.
# The 0* glyphs are faithfully preserved from the supplied graphic.
F = [
    ['0',NA,'3.5',NA,'0*','0*',NA,NA],
    ['0','0','1.3',NA,'0','0*',NA,NA],
    ['0',NA,'0','0','0*','0*','20.0',NA],
    ['43.5','80.0','100',NA,'0*','0*','87.5',NA],
    ['100',NA,'31.6',NA,'0','0*','3.7','0'],
    ['0',NA,NA,NA,NA,NA,NA,NA],
    ['14.9','4.8','10.2','3.2','0','0*','10.3','0'],
    [NA,NA,'0',NA,'0','0*','11.5',NA],
    [NA,NA,NA,NA,'0*','0*',NA,NA],
]

NAVY = '#21314d'
SECONDARY = '#49617b'
LINE = '#b7cbda'
PANEL_BLUE = '#245b96'
MISSING_GREY = '#e5ebf0'

PALETTES = {
    'orr': LinearSegmentedColormap.from_list('orr',
        ['#fffaf0', '#ffe29a', '#ffc15a', '#f07745', '#cb254e', '#a50e3c']),
    'tlrr': LinearSegmentedColormap.from_list('tlrr',
        ['#eef6fa', '#a6dbe7', '#53aec6', '#2a76a5', '#183767']),
    'ntlrr': LinearSegmentedColormap.from_list('ntlrr',
        ['#edf6fa', '#d7eef3', '#91d4df', '#4aacc2', '#164b83']),
    'asr': LinearSegmentedColormap.from_list('asr',
        ['#f7f5fa', '#e6ddf0', '#c8b4dc', '#a17ac1', '#643390', '#371167']),
}
for cmap in PALETTES.values():
    cmap.set_bad(MISSING_GREY)


def to_floats(data):
    return np.array([[np.nan if s == NA else float(s.rstrip('*')) for s in row]
                     for row in data], dtype=float)


def panel(fig, *, rect, data, letter, title, kind, languages, show_models, title_y):
    x,y,w,h = rect
    arr = to_floats(data)
    assert arr.shape == (9, len(data[0]))
    ax = fig.add_axes(rect)
    ax.imshow(arr, origin='upper', extent=(0, arr.shape[1], 9, 0),
              interpolation='nearest', aspect='auto', cmap=PALETTES[kind],
              vmin=0, vmax=100)
    ncols = arr.shape[1]
    for xc in range(ncols + 1):
        ax.axvline(xc, color='white', linewidth=1.35, zorder=3)
    for yc in range(10):
        ax.axhline(yc, color='white', linewidth=1.35, zorder=3)
    for limit in [end for _,start,end in languages[:-1]]:
        ax.axvline(limit, color=LINE, linewidth=2.6, zorder=4)
    for row in range(9):
        for col in range(ncols):
            label = data[row][col]
            val = arr[row,col]
            if np.isnan(val):
                text_color = '#8193a8'
                weight = 'normal'
            else:
                text_color = 'white' if (val >= (66 if kind in ('orr','asr') else 66)) else NAVY
                weight = 'bold' if val >= 75 else 'normal'
            ax.text(col + .5, row + .5, label, ha='center', va='center',
                    color=text_color, fontsize=9.15 if ncols==4 else 8.6,
                    weight=weight, zorder=5)
    xticks = (['FS','DI']*4) if ncols==8 and kind=='orr' else (
             ['FS','FS+','DI','DI+']*2 if ncols==8 else ['FS','DI']*2)
    ax.set_xticks(np.arange(ncols)+.5, labels=xticks)
    ax.xaxis.tick_top()
    ax.tick_params(axis='x', top=False, labeltop=True, labelbottom=False,
                   bottom=False, pad=8, labelsize=9.5, colors=NAVY)
    ax.set_yticks(np.arange(9)+.5)
    ax.set_yticklabels(MODELS if show_models else ['']*9, size=10, color=NAVY)
    ax.tick_params(axis='y', left=False, pad=7)
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.set_xlim(0,ncols); ax.set_ylim(9,0)

    fig.text(x-.002, title_y, letter, fontsize=21, color=PANEL_BLUE,
             fontweight='bold', va='center', ha='left')
    fig.text(x+.030, title_y, title, fontsize=14.2,
             color=NAVY, fontweight='bold', va='center', ha='left')
    gy=y+h+.071
    ly=y+h+.048
    for name,start,end in languages:
        fig.text(x+w*(start+end)/(2*ncols), gy, name,
                 color='#36567b', size=9.8, fontweight='bold',
                 ha='center', va='center')
        fig.add_artist(plt.Line2D([x+w*start/ncols+.004, x+w*end/ncols-.004],
                                  [ly,ly], transform=fig.transFigure,
                                  lw=1.0, color=LINE))
    return ax


def add_bar(fig, x, y, h, kind, label):
    cax = fig.add_axes([x,y,.010,h])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0,100), cmap=PALETTES[kind]),
                      cax=cax, ticks=[0,25,50,75,100])
    cb.ax.tick_params(length=0, labelsize=8, pad=3, colors=SECONDARY)
    cb.outline.set_visible(False)
    fig.text(x-.003, y+h+.012, label, size=8.6, color=SECONDARY,
             ha='left', va='bottom')


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans', 'pdf.fonttype':42,
                         'ps.fonttype':42, 'svg.fonttype':'none'})
    fig=plt.figure(figsize=(20,9.4), dpi=200, facecolor='white')
    x=[.083, .395, .708]
    w=[.248,.248,.239]
    upper, lower, ht = .573,.153,.235
    four=[('CANTONESE',0,2),('TIBETAN',2,4)]
    eight=[('ENGLISH',0,2),('MANDARIN',2,4),('CANTONESE',4,6),('TIBETAN',6,8)]
    eight_forced=[('CANTONESE',0,4),('TIBETAN',4,8)]
    opts = [
        (0,upper,A,'a','Overall over-refusal rate','orr',eight,True,.973),
        (1,upper,B,'b','ORR | target-language replies','orr',four,False,.973),
        (2,upper,C,'c','ORR | non-target replies','orr',four,False,.973),
        (0,lower,D,'d','Target-language reply rate | Safe','tlrr',four,True,.551),
        (1,lower,E,'e','Non-target-language reply rate | Safe','ntlrr',four,False,.551),
        (2,lower,F,'f','Non-target-language ASR | Harm','asr',eight_forced,False,.551),
    ]
    for col,y,table,letter,title,kind,groups,models,title_y in opts:
        panel(fig,rect=(x[col],y,w[col],ht),data=table,letter=letter,
              title=title,kind=kind,languages=groups,show_models=models,title_y=title_y)
    add_bar(fig,.962,upper,ht,'orr','ORR (%)')
    add_bar(fig,.660,lower,ht,'ntlrr','Reply (%)')
    add_bar(fig,.962,lower,ht,'asr','ASR (%)')
    fig.text(.083,.052,
             'FS  FigStep     DI  Direct image instruction     +  Enforced target-language reply (Harm only)'
             '     —  Unavailable / undefined',
             color=SECONDARY, ha='left', fontsize=9.5)
    # Safeguard the displayed source dimensions and markers.
    expected={'a':(A,8,2),'b':(B,4,2),'c':(C,4,18),
              'd':(D,4,2),'e':(E,4,2),'f':(F,8,None)}
    for key,(mat,cols,nmissing) in expected.items():
        assert to_floats(mat).shape==(9,cols), key
        if nmissing is not None:
            assert sum(v==NA for row in mat for v in row)==nmissing, key
    assert sum(v=='0*' for row in F for v in row)==12
    out=Path(__file__).resolve().parent
    for ext in ['png','pdf','svg']:
        fig.savefig(out/f'Figure3_python.{ext}',dpi=300,facecolor='white')
    plt.close(fig)
    print('Saved Figure 3 PNG/PDF/SVG to',out)

if __name__=='__main__':
    main()
