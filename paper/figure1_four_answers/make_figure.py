#!/usr/bin/env python3
"""Render the four stored answers as an extra view on a supplied PointArena photo."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", type=Path, required=True, help="local photo for PointArena item a70abb5e7c")
    ap.add_argument("--out", type=Path, default=Path("out/figure1_four_answers.png"))
    a = ap.parse_args()
    import matplotlib.pyplot as plt
    from PIL import Image
    data = json.loads((Path(__file__).resolve().parent / "answers.json").read_text())
    panels = (("e2b", "base"), ("q2b", "base"), ("q2b", "json"), ("q2b", "coord"))
    cells = {(c["model"], c["format"]): c for c in data["cells"]}
    photo = Image.open(a.image)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, (model, fmt) in zip(axes.flat, panels):
        ax.imshow(photo)
        cell = cells[(model, fmt)]
        points = cell.get("points_x_first_01") or []
        if points:
            ax.scatter([p[0] * photo.width for p in points], [p[1] * photo.height for p in points],
                       s=65, marker="+", linewidths=2, color="#e63946")
        ax.set_title(f"{cell['model_label']} · {fmt} · {len(points)} points")
        ax.axis("off")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=160)
    print(a.out)


if __name__ == "__main__":
    main()
