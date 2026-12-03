#!/usr/bin/env python3
"""Download pinned public source repositories and the PointArena scoring masks.

Run `python data/download.py --list` to see the sources and the manual steps for
sources without a verified repository snapshot. Data sources keep their own terms.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

HF = {
    # source: (dataset repository, exact revision)
    "pixmo-points": ("allenai/pixmo-points", "2b5c6931e790e00ae00d4a2857e5f95d88f09a66"),
    "refcoco": ("jxu124/refcoco", "9fba8200c5326e996f789191f095bd464ef1d09e"),
    "refcoco-plus": ("jxu124/refcocoplus", "12e20b0b6039fbf656e89e2f26597e84c1037847"),
    "refcocog": ("jxu124/refcocog", "55319436ad54b9480cefda6b9d64397de92456dd"),
    "cocount": ("BBVisual/CoCount-train", "dfdcd06340dd4a94ed4dfd2e7110842511a10c36"),
    "pointarena": ("PointArena/pointarena-data", "77ec5dca697b25025e655e2ec34fd2207856924c"),
    "pixmo-points-eval": ("allenai/pixmo-points-eval", "e237f0491ca49bf8dec04e06fc0c3807a37ef157"),
    "grefcoco": ("FudanCVL/gRefCOCO", "81eede59b3ac070049f597d023c0ff08d1fb80e9"),
    "vqav2": ("HuggingFaceM4/VQAv2", "4b98c864262e9db184eb039e85e97e6630825b6a"),
    "plotqa": ("achang/plot_qa", "e9da2cdb45c671f3faf63449e6c329f0c3281aa0"),
    "ai2d": ("lmms-lab-encoder/ai2d", "c83a9b9692933aff8349157c88a413df9d02c4e5"),
    "open-images-v7": ("nlphuji/open_images_dataset_v7", "73f3245a756410b696934d4f048787174ce5a715"),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866"),
    "openassistant-guanaco": ("timdettmers/openassistant-guanaco", "831dabac2283d99420cda0b673d7a2a43849f17a"),
    "glaive-function-calling-v2": ("glaiveai/glaive-function-calling-v2", "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac"),
    "realworldqa": ("xai-org/RealworldQA", "17e7f75e092e47169732462ea3cdfebe911105dd"),
    "flickr30k-metadata": ("HuggingFaceM4/flickr30k", "6f2d7325c4141750b9d3707c0002fc89a0543584"),
    "textvqa": ("facebook/textvqa", "30a47cfa557c996f64903f01250799d453be6215"),
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84"),
}
MANUAL = {
    "coco-2014": "Download COCO 2014 photos and annotations from https://cocodataset.org/#download into data/raw/coco-2014/.",
    "coco-2017": "Download COCO 2017 photos and annotations from https://cocodataset.org/#download into data/raw/coco-2017/.",
    "fsc-147": "Obtain FSC-147 annotations and photographs from the original FSC-147 project; place them in data/raw/fsc-147/.",
    "vcr": "Request VCR access at https://visualcommonsense.com/ and place its images and questions in data/raw/vcr/.",
    "textocr": "Obtain the original TextOCR data at https://textvqa.org/textocr/dataset/ and place it in data/raw/textocr/.",
    "bfcl": "Obtain the Berkeley Function Calling Leaderboard release at https://gorilla.cs.berkeley.edu/leaderboard.html and place it in data/raw/bfcl/.",
    "flickr30k-images": "Request authorized Flickr30k photos through the original source and place them in data/raw/flickr30k/.",
}


def masks_only(out: Path) -> None:
    from huggingface_hub import hf_hub_download
    repo, revision = HF["pointarena"]
    archive = hf_hub_download(repo_id=repo, repo_type="dataset", revision=revision, filename="selected_masks.zip")
    masks = out / "raw/pointarena/masks"
    masks.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if member.is_dir() or "__MACOSX" in member.filename or member.filename.startswith("._"):
                continue
            name = Path(member.filename).name
            if name.endswith(".png"):
                (masks / name).write_bytes(z.read(member))
    print(f"PointArena masks ready: {masks}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out",type=Path,default=Path("data"),help="data directory (default: data)")
    ap.add_argument("--list",action="store_true",help="show pinned repositories and manual sources")
    ap.add_argument("--source",action="append",choices=sorted(HF),help="download one pinned repository; repeat for several")
    ap.add_argument("--all-hf",action="store_true",help="download all pinned Hugging Face repositories")
    ap.add_argument("--table3-masks-only",action="store_true",help="download only PointArena masks for the stored-answer scorer")
    args=ap.parse_args()
    if args.list:
        for key,(repo,revision) in HF.items():print(f"{key:28} {repo}@{revision}")
        print("\nManual source steps:")
        for key,instruction in MANUAL.items():print(f"{key:28} {instruction}")
        return
    if args.table3_masks_only:
        masks_only(args.out)
        return
    selected=list(HF) if args.all_hf else (args.source or [])
    if not selected:
        ap.error("select --list, --source NAME, --all-hf or --table3-masks-only")
    from huggingface_hub import snapshot_download
    for name in selected:
        repo,revision=HF[name]
        local=args.out / "raw" / name
        local.mkdir(parents=True,exist_ok=True)
        snapshot_download(repo_id=repo,repo_type="dataset",revision=revision,local_dir=local)
        print(f"{name}: {repo}@{revision} -> {local}")
    if args.all_hf:
        print("The direct sources need manual access and placement; run --list for their steps.")


if __name__ == "__main__":
    main()
