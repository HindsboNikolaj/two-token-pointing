"""Score stored PointArena answers with the official evaluator's rule.

The rule follows pointarena/pointarena at 16dab31, model_evaluator.py. Every call_* function keeps only the first point on
a record that is not a counting record (for example lines 398 to 400). A counting record needs
exactly the release's declared count (line 1500). Every kept point must then fall on a mask
pixel (lines 1513 to 1518): is_point_in_mask (line 1226) truncates the pixel coordinates with
int() and reads the release PNG, where a value above 127 is inside (load_mask, line 1202).
An answer with no point fails. Points come from each answer's parsed `scored` list, in the
order the model gave them, as percent of the photograph, which is the release image.
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
import os
# masks/ of the PointArena release (PointArena/pointarena-data@77ec5dca); set POINTARENA_DIR to its root
MASKS = Path(os.environ.get('POINTARENA_DIR', 'data/raw/pointarena')) / 'masks'
MAP = json.loads((HERE / 'pointarena_items.json').read_text())['records']
_masks = {}


def mask(name):
    if name not in _masks:
        a = np.array(Image.open(MASKS / name))
        _masks[name] = a > 127 if a.ndim == 2 else np.any(a > 127, axis=2)
    return _masks[name]


def points(answer):
    if 'pts' in answer:                       # packed answers (paper/stored_answers/*.jsonl.xz): [x %, y %] already read
        return [tuple(p) for p in answer['pts']]
    return [(p['x_pct'], p['y_pct']) for p in ((answer.get('parsed') or {}).get('scored') or [])
            if p.get('x_pct') is not None and p.get('y_pct') is not None]


def official_right(answer):
    rec = MAP[answer['id']]
    pts = points(answer)
    if not pts:
        return False
    if rec['category'] == 'counting':
        if len(pts) != rec['count']:
            return False
    else:
        pts = pts[:1]
    m = mask(rec['mask_filename'])
    w, h = rec['size']
    for x_pct, y_pct in pts:
        x, y = int(x_pct / 100 * w), int(y_pct / 100 * h)
        if not (0 <= x < w and 0 <= y < h):
            return False
        # Three release masks are smaller than their photographs. There the evaluator's
        # mask[pixel_y, pixel_x] raises, and its except clause counts a failure (line 1541).
        if y >= m.shape[0] or x >= m.shape[1] or not m[y, x]:
            return False
    return True


def official_count(rows):
    """(right, n) over the rows, counting the first answer of a repeated id, as the table does."""
    seen, right = set(), 0
    for r in rows:
        if r['id'] in seen:
            continue
        seen.add(r['id'])
        right += official_right(r)
    return right, len(seen)
