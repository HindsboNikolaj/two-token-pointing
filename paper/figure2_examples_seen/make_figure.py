#!/usr/bin/env python3
"""Draw main Figure 2 from the PointArena scores in results.json."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
for style in ('regular', 'bold', 'italic'):
    font_manager.fontManager.addfont(str(HERE.parent / 'fonts' / f'texgyretermes-{style}.ttf'))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['TeX Gyre Termes'],
                     'font.size': 8, 'pdf.fonttype': 42, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 300})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=HERE / 'out')
    args = parser.parse_args()
    record = json.loads((HERE / 'results.json').read_text())
    points = record['points']
    coord = sorted((p for p in points if p['model'] == 'q2b' and p['arm'] == 'coord'
                    and p['role'] == 'main' and p['epochs'] == 1), key=lambda p: p['rows'])
    json_rows = sorted((p for p in points if p['model'] == 'q2b' and p['arm'] == 'json'
                        and p['role'] == 'main'), key=lambda p: p['rows'])
    assert [(p['rows'], p['pointarena']) for p in coord] == [(4999, 19.3), (14997, 54.5), (49990, 68.0), (100000, 71.5)]
    assert [(p['rows'], p['pointarena']) for p in json_rows] == [(4999, 68.8), (14997, 70.8), (49990, 71.0)]
    released = record['released']['q2b']['pointarena']
    assert released == 57.2

    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    fig.subplots_adjust(left=.115, right=.975, bottom=.20, top=.88)
    ax.set_facecolor('#f3f1ee')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='white', linewidth=1)
    ax.plot([p['rows'] for p in coord], [p['pointarena'] for p in coord],
            color='#6c54a7', marker='o', markersize=4, linewidth=1.6)
    ax.plot([p['rows'] for p in json_rows], [p['pointarena'] for p in json_rows],
            color='#4f8edb', marker='^', markerfacecolor='white', markeredgewidth=1.1,
            markersize=5, linestyle=':', linewidth=1.4)
    ax.axhline(released, color='#8a8988', linestyle=':', linewidth=1)
    ax.set_xlim(0, 108000); ax.set_ylim(15, 82)
    ax.set_xticks([0, 25000, 50000, 75000, 100000], ['0', '25k', '50k', '75k', '100k'])
    ax.set_yticks([20, 30, 40, 50, 60, 70, 80])
    ax.set_xlabel('Training examples (one epoch)')
    ax.set_ylabel('PointArena (%)')
    ax.text(2100, 58.3, 'Released 57.2', fontsize=7, color='#777777')
    ax.text(29500, 75.5, 'JSON + greedy 71.0', fontsize=7, color='#4f8edb')
    ax.text(92000, 73.8, 'Ours 71.5', fontsize=7, color='#6c54a7', ha='right')
    ax.text(.0, 1.025, 'Qwen3.5-2B', transform=ax.transAxes, fontweight='bold', fontsize=8)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_dir / 'fig_seen.pdf', metadata={'CreationDate': None})
    fig.savefig(args.out_dir / 'fig_seen.png')
    plt.close(fig)
    print('Figure 2: coord', [p['pointarena'] for p in coord], 'JSON',
          [p['pointarena'] for p in json_rows], 'released', released)


if __name__ == '__main__':
    main()
