#!/usr/bin/env python3
"""Print Table S9 PointArena scores from the retained Figure 2 results."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = [('q2b', 'Qwen3.5-2B'), ('e2b', 'Gemma 4 E2B'),
          ('e4b', 'Gemma 4 E4B'), ('q9b', 'Qwen3.5-9B')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'supplement_table.tex')
    args = parser.parse_args()
    data = json.loads((HERE / 'results.json').read_text())
    points = [p for p in data['points'] if p['role'] == 'main' and p['epochs'] <= 3]
    lines = []
    for model, label in MODELS:
        arms = ('coord', 'json') if model == 'q2b' else ('coord',)
        for arm in arms:
            rows = sorted({p['rows'] for p in points if p['model'] == model and p['arm'] == arm})
            for n in rows:
                vals = {}
                for p in points:
                    if (p['model'], p['arm'], p['rows']) == (model, arm, n):
                        vals[p['epochs']] = p['pointarena']
                cells = [f'{vals[e]:.1f}' if e in vals else '' for e in (1, 2, 3)]
                lines.append(f"{label} & {'Coord.' if arm == 'coord' else 'JSON'} & {n:,} & " + ' & '.join(cells) + r' \\')
    assert len(lines) == 12, len(lines)
    tex = r'''% Table S9, generated from results.json by make_supplement_table.py
\begin{table}[t]
\centering\small
\begin{tabular}{llrccc}
\toprule
Model & Answer & Rows & 1 ep. & 2 ep. & 3 ep. \\
\midrule
''' + '\n'.join(lines) + r'''
\bottomrule
\end{tabular}
\caption{More rows help more than more epochs: Qwen3.5-2B reaches 71.5 with 100,000 rows in one epoch, against 70.1 with 49,990 rows over three. PointArena accuracy (\%) by training rows and epochs; examples seen = rows $\times$ epochs. Coordinate-token runs use our decoding scheme; JSON runs decode greedily. Released models: Gemma 4 E2B 45.9, E4B 59.2, Qwen3.5-2B 57.2, Qwen3.5-9B 74.4.}
\label{tab:s-seen}
\end{table}
'''
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(tex)
    print('Table S9: 12 rows; Qwen3.5-2B Coord. 49,990 = 68.0 / 69.4 / 70.1')


if __name__ == '__main__':
    main()
