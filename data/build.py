"""Build the training set of Table 2 from downloaded source records.

Each source is sampled with the paper's quotas and seed (20261111); train and
validation are split by image. Selection omits the listed evaluation photos by
COCO image id across versions and by file SHA256, then refills source quotas.
The final check compares every selected row with all nine evaluation sets and
removes any remaining evaluation photo or duplicate without refill.

COCO 2014 and COCO 2017 split the same photos differently: a photo keeps its
COCO image id, and many COCO 2014 validation photos sit in COCO 2017 train.
Evaluation sets built on one version and training sources built on the other
can therefore share photos. This builder matches every evaluation photo by
COCO image id across both versions and by file hash, and keeps it out of training.

The build writes model-ready rows, data/manifests/, and data/datacard.json.
"""
import argparse, csv, glob, hashlib, json, os, random, re, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE = ROOT / "data" / "exclude"
CORPUS = Path(os.environ.get("COORDPOINT_CORPUS", ROOT / "data" / "sources"))
SEED = 20261111
VM_DATASETS = ""  # Output records refer to images in their generated dataset directory.
POINT_SRC = ["pixmo/points", "cocount/train", "fsc147/train"]
REF_SHARE = 0.20
COUNT_SRC = ["cocount/train", "fsc147/train"]
DETECT_REF = ["refcoco/refcoco_unc", "refcoco/refcocoplus_unc", "refcoco/refcocog_umd"]
MAX_PTS, MAX_BOX = 40, 20
ID_KEY = re.compile(r"^([a-z0-9]+)_image_id$")


def h01(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16) / 16 ** 12


def q(v):
    return min(1000, max(0, round(float(v) * 1000)))


def upstream_ids(meta):
    return {f"{m.group(1)}:{v}" for k, v in meta.items() if (m := ID_KEY.match(k)) and v is not None}


def normalize_text(s):
    return re.sub(r"\s+", " ", (s or "").strip()).rstrip(".").strip()


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0


def dedup(bxs):
    """COCO unified merges several annotation layers (instances, panoptic, ...): one object can appear twice."""
    out = []
    for b in bxs:
        if all(iou(b, o) < 0.7 for o in out):
            out.append(b)
    return out


def inner_point(obj, w, h):
    """The pixel deepest inside the object's mask (largest distance to the outline), as [x, y] fractions."""
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy.ndimage import distance_transform_edt
    s = 256 / max(w or 1, h or 1)
    W, H = max(8, round((w or 256) * s)), max(8, round((h or 256) * s))
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    for poly in obj.get("polygon") or []:
        if len(poly) >= 6:
            d.polygon([(poly[i] * W, poly[i + 1] * H) for i in range(0, len(poly) - 1, 2)], fill=1)
    a = np.array(m)
    if a.sum() < 4:
        return None
    dt = distance_transform_edt(a)
    y, x = np.unravel_index(int(dt.argmax()), dt.shape)
    return [(x + 0.5) / W, (y + 0.5) / H]


def candidates(src, r, rng, coco_things):
    """Training examples from one record: list of (kind, target, items, absent)."""
    objs = [o for o in (r["objects"] or []) if (o.get("image") or 0) == 0]
    out = []
    if src in POINT_SRC:
        by = defaultdict(list)
        for o in objs:
            if o.get("points") and o.get("label"):
                p = o["points"]
                if len(p) == 2:
                    by[normalize_text(o["label"]).lower()].append(p)
        for lab, pts in by.items():
            if lab and 1 <= len(pts) <= MAX_PTS:
                out.append(("point", lab, pts, False))
    elif src == "coco2017/unified":   # "nothing there" only: COCO's thing labels are exhaustive
        present = {o["label"] for o in objs if o.get("label") and (o.get("category_id") or 999) <= 90}
        missing = sorted(coco_things - present)
        if missing:
            out.append(("absent", rng.choice(missing), [], True))
    else:   # refcoco: one referring expression -> one point inside its mask
        im = (r["images"] or [{}])[0]
        for o in objs:
            ex = [normalize_text(e) for e in (o.get("expressions") or []) if normalize_text(e)]
            if ex and o.get("polygon"):
                p = inner_point(o, im.get("width"), im.get("height"))
                if p:
                    out.append(("point", rng.choice(ex), [p], False))
    rng.shuffle(out)
    return out


def collect(job):
    """Worker: one source in seeded order -> candidate examples per (kind, split), images written."""
    src, want, excl_path, out_dir, coco_things = job
    excl = json.load(open(excl_path))
    bad_sha, bad_id = set(excl["sha256"]), set(excl["upstream_ids"])
    bad_sha.update(json.loads((EXCLUDE / "quality_sha256.json").read_text())["sha256"])
    files = sorted(glob.glob(str(CORPUS / src / "**/*.parquet"), recursive=True))
    random.Random(f"{SEED}:{src}").shuffle(files)
    got, stats = defaultdict(list), Counter()
    done = lambda: all(len(got[k]) >= n for k, n in want.items())
    img_dir = Path(out_dir) / "images"
    for f in files:
        if done():
            break
        pf = pq.ParquetFile(f)
        for rg in random.Random(f"{SEED}:{f}").sample(range(pf.num_row_groups), pf.num_row_groups):
            if done():
                break
            rows = pf.read_row_group(rg, columns=["id", "images", "objects", "meta"]).to_pylist()
            random.Random(f"{SEED}:{f}:{rg}").shuffle(rows)
            for r in rows:
                stats["rows"] += 1
                ims = r["images"] or []
                if len(ims) != 1 or not ims[0].get("bytes"):
                    stats["skip_images"] += 1
                    continue
                im = ims[0]
                meta = json.loads(r["meta"]) if r["meta"] else {}
                ups = upstream_ids(meta)
                if im.get("sha256") in bad_sha or ups & bad_id:
                    stats["eval_photo_skipped"] += 1
                    continue
                rng = random.Random(f"{SEED}:{r['id']}")
                g = sorted(ups)[0] if ups else "img:" + im["sha256"]
                split = "val" if h01(f"{SEED}:split:{g}") < 0.10 else "train"
                kept = False
                for kind, target, items, absent in candidates(src, r, rng, coco_things):
                    key = (kind, split)
                    if len(got[key]) >= want.get(key, 0):
                        continue
                    ext = {"jpeg": "jpg"}.get((im.get("format") or "jpeg").lower(), (im.get("format") or "jpg").lower())
                    p = img_dir / im["sha256"][:2] / f"{im['sha256']}.{ext}"
                    if not p.exists():
                        p.parent.mkdir(parents=True, exist_ok=True)
                        tmp = p.with_suffix(f".{os.getpid()}.tmp")
                        tmp.write_bytes(im["bytes"])
                        os.replace(tmp, p)
                    got[key].append({"record_id": r["id"], "source": src, "group": g, "split": split,
                                     "image_local": str(p), "image_sha256": im["sha256"],
                                     "width": im.get("width"), "height": im.get("height"),
                                     "kind": "point",
                                     "target": target, "items": items, "absent": absent,
                                     "upstream_ids": sorted(ups)})
                    kept = True
                    break   # one example per record
                stats["kept" if kept else "no_candidate"] += 1
    return src, dict(got), dict(stats)


def waterfill(total, caps):
    alloc = {k: 0 for k in caps}
    left, open_ = total, [k for k in caps if caps[k] > 0]
    while left > 0 and open_:
        share = left // len(open_) or 1
        for k in list(open_):
            take = min(share, caps[k] - alloc[k], left)
            alloc[k] += take
            left -= take
            if alloc[k] >= caps[k]:
                open_.remove(k)
            if left == 0:
                break
    return alloc, left


def render(ex):
    """The training row: prompt, JSON answer, compact bins (x first, 0-1000)."""
    kind = ex["kind"]
    prompt = f"{kind}: {ex['target']}"
    if kind == "point" or ex["absent"]:
        items = [[q(x), q(y)] for x, y in ex["items"]]
        js = [{"point": it} for it in items]
    else:
        items = [[q(x1), q(y1), q(x2), q(y2)] for x1, y1, x2, y2 in ex["items"]]
        js = [{"box": it} for it in items]
    return {"id": ex["id"], "skill": kind, "dataset": ex["source"], "image": ex["image"], "prompt": prompt,
            "absent": ex["absent"], "n_items": len(items), "answer_text": json.dumps(js),
            "answer_bins": [v for it in items for v in it], "contract": "v1"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=50_000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--out-root", default=str(ROOT / "data" / "output"),
                    help="the set is written to <out-root>/<name>/")
    a = ap.parse_args()
    if a.smoke:
        a.total = 500
    size_label = f"{a.total // 1000}k" if a.total >= 1000 else str(a.total)
    id_namespace = "contract" + f"-{size_label}"
    output_name = f"training-{size_label}"
    out = Path(a.out_root) / (f"{output_name}-smoke" if a.smoke else output_name)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    excl_path = EXCLUDE / "selection.json"
    coco_things = sorted({"person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
                          "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
                          "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
                          "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
                          "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
                          "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
                          "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
                          "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
                          "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
                          "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"})
    assert len(coco_things) == 80
    # quotas (train; val = total/9 by the same shares)
    def quota(total):
        ab = round(total * 0.1)
        ref = round((total - ab) * REF_SHARE)
        return {"absent": ab, "ref": ref, "rest": total - ab - ref}
    Q = {"train": quota(a.total), "val": quota(round(a.total / 9))}
    over = 1.3
    want = {"pixmo/points": {("point", sp): int(over * Q[sp]["rest"]) + 20 for sp in Q}}
    for s in COUNT_SRC:
        want[s] = {("point", sp): int(over * Q[sp]["rest"] / 2) + 20 for sp in Q}
    for s in DETECT_REF:
        want[s] = {("point", sp): int(over * Q[sp]["ref"] / 3) + 20 for sp in Q}
    want["coco2017/unified"] = {("absent", sp): int(over * Q[sp]["absent"]) + 20 for sp in Q}
    jobs = [(s, w, str(excl_path), str(out), set(coco_things)) for s, w in want.items()]
    pools, stats = {}, {}
    with Pool(a.workers) as pool:
        for src, got, st in pool.imap_unordered(collect, jobs):
            pools[src], stats[src] = got, st
            print(f"[{time.strftime('%H:%M:%S')}] {src:26s} " + " ".join(f"{k[0]}/{k[1]}={len(v)}" for k, v in sorted(got.items()))
                  + f"  rows {st.get('rows', 0)} eval-skip {st.get('eval_photo_skipped', 0)}", flush=True)

    rows, alloc_log = {"train": [], "val": []}, {}
    seen = set()   # one row per (photo, target) across sources and splits
    for src in sorted(pools):
        for key in sorted(pools[src]):
            keep = []
            for r in pools[src][key]:
                k = (r["image_sha256"], r["target"].lower())
                if k not in seen:
                    seen.add(k)
                    keep.append(r)
            pools[src][key] = keep
    for sp in Q:
        ar, short = waterfill(Q[sp]["ref"], {s: len(pools[s].get(("point", sp), [])) for s in DETECT_REF})
        cnt = {s: min(len(pools[s].get(("point", sp), [])), round(Q[sp]["rest"] * 0.1)) for s in COUNT_SRC}   # all they have, <=10% each
        pix = Q[sp]["rest"] + short - sum(cnt.values())
        alloc = {**ar, **cnt, "pixmo/points": pix}
        assert len(pools["pixmo/points"].get(("point", sp), [])) >= pix, ("pixmo short", sp, pix)
        for s, k in alloc.items():
            rows[sp] += pools[s].get(("point", sp), [])[:k]
        ab = pools["coco2017/unified"].get(("absent", sp), [])[:Q[sp]["absent"]]
        rows[sp] += ab
        alloc_log[sp] = {"alloc": alloc, "absent": len(ab)}

    for sp in rows:
        for r in rows[sp]:
            r["id"] = f"{id_namespace}:{sp}:{hashlib.sha1((r['record_id'] + r['kind'] + r['target']).encode()).hexdigest()[:12]}"
            r["image"] = r["image_local"]
        # stratified order: any prefix keeps the (kind, source, absent) mix
        by = defaultdict(list)
        for r in rows[sp]:
            by[(r["kind"], r["source"], r["absent"])].append(r)
        keyed = [((i + h01(f"{SEED}:jit:{r['id']}")) / len(rs), r["id"], r) for rs in by.values() for i, r in enumerate(rs)]
        rows[sp] = [r for _, _, r in sorted(keyed, key=lambda t: (t[0], t[1]))]

    # COCO 2014 and 2017 share photos under the same image id.
    # Match evaluation photos by COCO id across versions and by SHA256.
    # Keep evaluation photos out of training selection and the final check.
    photo_keys = json.loads((EXCLUDE / "all_evaluation.json").read_text())
    final_sha = set(photo_keys["sha256"])
    final_ids = set(photo_keys["upstream_ids"])
    duplicate_sha = set(json.loads((EXCLUDE / "duplicate_photo_sha256.json").read_text())["sha256"])
    final_counts = {}
    for sp in rows:
        before = len(rows[sp])
        rows[sp] = [r for r in rows[sp]
                    if r["image_sha256"] not in final_sha
                    and not set(r["upstream_ids"]) & final_ids
                    and r["image_sha256"] not in duplicate_sha]
        final_counts[sp] = before - len(rows[sp])
    g_tr, g_va = {r["group"] for r in rows["train"]}, {r["group"] for r in rows["val"]}
    checks = {"shared_groups_train_val": len(g_tr & g_va),
              "evaluation_photo_hits": sum(r["image_sha256"] in final_sha or
                                           bool(set(r["upstream_ids"]) & final_ids)
                                           for split in rows for r in rows[split]),
              "duplicate_photo_hits": sum(r["image_sha256"] in duplicate_sha
                                          for split in rows for r in rows[split]),
              "repeated_ids": sum(len(rows[split]) - len({r["id"] for r in rows[split]})
                                  for split in rows)}
    assert not any(checks.values()), checks
    hashes = {}
    for sp in rows:
        with open(out / f"{sp}.jsonl", "w") as f:
            for r in rows[sp]:
                f.write(json.dumps(render(r)) + "\n")
        hashes[f"{sp}.jsonl"] = hashlib.sha256((out / f"{sp}.jsonl").read_bytes()).hexdigest()
        with open(out / f"{sp}.canonical.jsonl", "w") as f:
            for r in rows[sp]:
                f.write(json.dumps(r) + "\n")
    used = {r["image_local"] for s in rows for r in rows[s]}
    pruned = 0
    for f in (out / "images").glob("*/*"):
        if str(f) not in used:
            f.unlink()
            pruned += 1
    c = lambda rs, key: dict(Counter(key(r) for r in rs).most_common())
    source_counts = {sp: c(rs, lambda r: r["source"]) for sp, rs in rows.items()}
    id_hash = lambda rs: hashlib.sha256(("\n".join(sorted(r["id"] for r in rs)) + "\n").encode()).hexdigest()
    id_sha256 = {sp: id_hash(rows[sp]) for sp in rows}
    id_sha256["all"] = id_hash(rows["train"] + rows["val"])
    standard_build = a.total == 50_000 and not a.smoke
    manifests = ROOT / "data" / "manifests" if standard_build else out / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    names = {"pixmo/points": "pixmo_points", "refcoco/refcoco_unc": "refcoco",
             "refcoco/refcocoplus_unc": "refcoco_plus", "refcoco/refcocog_umd": "refcocog",
             "cocount/train": "cocount", "fsc147/train": "fsc147",
             "coco2017/unified": "coco2017_absent"}
    for source, stem in names.items():
        with (manifests / f"{stem}.tsv").open("w", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(("split", "record_id", "image_sha256"))
            for sp in ("train", "val"):
                for r in rows[sp]:
                    if r["source"] == source:
                        writer.writerow((sp, r["record_id"], r["image_sha256"]))
    card = {"name": "two-token-pointing", "seed": SEED,
            "train": len(rows["train"]), "val": len(rows["val"]),
            "by_split_source": source_counts, "id_list_sha256": id_sha256,
            "checks": checks, "selection": {"quotas": Q, "allocation": alloc_log},
            "files_sha256": hashes}
    card_paths = [out / "datacard.json"]
    if standard_build:
        card_paths.append(ROOT / "data" / "datacard.json")
    for card_path in card_paths:
        card_path.write_text(json.dumps(card, indent=2) + "\n")
    print(json.dumps({k: card[k] for k in ("train", "val", "checks")}, indent=1))
    print(json.dumps({"by_split_source": source_counts, "id_list_sha256": id_sha256, "final_check": final_counts}, indent=1))


if __name__ == "__main__":
    main()
