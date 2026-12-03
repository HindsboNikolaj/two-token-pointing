# Datasets and downloads

The paper uses public sources for 49,990 pointing examples, 17,205 self-replay prompts and the evaluations below. The table names the exact paper role, a Hugging Face dataset repository when one was found, a pinned revision, the licence declared by its card, and approximate **repository storage** (not the amount this project selects). The revisions marked verified were checked against the Hugging Face dataset API and its `/revision/<sha>` endpoint on 19 November 2026. An empty licence field means the card did not declare one; it does not grant permission. A mirror is not automatically proven byte-identical to the source used in the paper.

| Dataset | Paper use | Hugging Face dataset @ revision | Card licence | Approx. storage / status |
|---|---|---|---|---|
| PixMo-Points train | Section 3 pointing set, 32,032 selected | [`allenai/pixmo-points@2b5c6931e790e00ae00d4a2857e5f95d88f09a66`](https://huggingface.co/datasets/allenai/pixmo-points/tree/2b5c6931e790e00ae00d4a2857e5f95d88f09a66) | odc-by | 514 MB; source; API verified |
| RefCOCO | Section 3 pointing set, part of 9,000 | [`jxu124/refcoco@9fba8200c5326e996f789191f095bd464ef1d09e`](https://huggingface.co/datasets/jxu124/refcoco/tree/9fba8200c5326e996f789191f095bd464ef1d09e) | not stated | 576 MB; mirror; API verified |
| RefCOCO+ | Section 3 pointing set, part of 9,000 | [`jxu124/refcocoplus@12e20b0b6039fbf656e89e2f26597e84c1037847`](https://huggingface.co/datasets/jxu124/refcocoplus/tree/12e20b0b6039fbf656e89e2f26597e84c1037847) | not stated | 379 MB; mirror; API verified |
| RefCOCOg | Section 3 training and evaluation | [`jxu124/refcocog@55319436ad54b9480cefda6b9d64397de92456dd`](https://huggingface.co/datasets/jxu124/refcocog/tree/55319436ad54b9480cefda6b9d64397de92456dd) | not stated | 914 MB; pinned evaluation mirror; API verified |
| CoCount | Section 3 counting, part of 3,965 | [`BBVisual/CoCount-train@dfdcd06340dd4a94ed4dfd2e7110842511a10c36`](https://huggingface.co/datasets/BBVisual/CoCount-train/tree/dfdcd06340dd4a94ed4dfd2e7110842511a10c36) | not stated | 2.7 GB; source; API verified |
| PointArena | Table 3 and prompt bank | [`PointArena/pointarena-data@77ec5dca697b25025e655e2ec34fd2207856924c`](https://huggingface.co/datasets/PointArena/pointarena-data/tree/77ec5dca697b25025e655e2ec34fd2207856924c) | not stated | 4.0 GB; exact pinned release; API verified |
| PixMo-Points eval | Table 3 evaluation | [`allenai/pixmo-points-eval@e237f0491ca49bf8dec04e06fc0c3807a37ef157`](https://huggingface.co/datasets/allenai/pixmo-points-eval/tree/e237f0491ca49bf8dec04e06fc0c3807a37ef157) | odc-by | 8 MB; source; API verified |
| gRefCOCO | Prompting no-target bank | [`FudanCVL/gRefCOCO@81eede59b3ac070049f597d023c0ff08d1fb80e9`](https://huggingface.co/datasets/FudanCVL/gRefCOCO/tree/81eede59b3ac070049f597d023c0ff08d1fb80e9) | not stated | 179 MB; pinned evaluation mirror; API verified |
| VQAv2 | Section 6 self-replay, 1,235 | [`HuggingFaceM4/VQAv2@4b98c864262e9db184eb039e85e97e6630825b6a`](https://huggingface.co/datasets/HuggingFaceM4/VQAv2/tree/4b98c864262e9db184eb039e85e97e6630825b6a) | not stated | 43.2 GB; mirror; API verified |
| PlotQA | Section 6 self-replay, subset of 2,500 | [`achang/plot_qa@e9da2cdb45c671f3faf63449e6c329f0c3281aa0`](https://huggingface.co/datasets/achang/plot_qa/tree/e9da2cdb45c671f3faf63449e6c329f0c3281aa0) | cc | 32.2 GB; mirror, equivalence unconfirmed; API verified |
| AI2D | Section 6 self-replay, subset of 2,500 | [`lmms-lab-encoder/ai2d@c83a9b9692933aff8349157c88a413df9d02c4e5`](https://huggingface.co/datasets/lmms-lab-encoder/ai2d/tree/c83a9b9692933aff8349157c88a413df9d02c4e5) | not stated | 139 MB; mirror, equivalence unconfirmed; API verified |
| Open Images v7 | Section 6 self-replay, 2,000 | [`nlphuji/open_images_dataset_v7@73f3245a756410b696934d4f048787174ce5a715`](https://huggingface.co/datasets/nlphuji/open_images_dataset_v7/tree/73f3245a756410b696934d4f048787174ce5a715) | not stated | 7.0 GB; mirror, equivalence unconfirmed; API verified |
| GSM8K | Section 6 self-replay, 2,000; Table 5 | [`openai/gsm8k@740312add88f781978c0658806c59bc2815b9866`](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) | MIT | 12 MB; source; API revision verified |
| OpenAssistant Guanaco | Section 6 self-replay, 1,000 | [`timdettmers/openassistant-guanaco@831dabac2283d99420cda0b673d7a2a43849f17a`](https://huggingface.co/datasets/timdettmers/openassistant-guanaco/tree/831dabac2283d99420cda0b673d7a2a43849f17a) | not stated | 205 MB; source; API verified |
| glaive function calling v2 | Section 6 self-replay, 1,000 | [`glaiveai/glaive-function-calling-v2@e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac`](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2/tree/e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac) | apache-2.0 | 1.7 GB; source; API verified |
| RealWorldQA | Table 5 evaluation | [`xai-org/RealworldQA@17e7f75e092e47169732462ea3cdfebe911105dd`](https://huggingface.co/datasets/xai-org/RealworldQA/tree/17e7f75e092e47169732462ea3cdfebe911105dd) | cc-by-nd-4.0 | 678 MB; source; API verified |
| Flickr30k | Table 5 captions | [`HuggingFaceM4/flickr30k@6f2d7325c4141750b9d3707c0002fc89a0543584`](https://huggingface.co/datasets/HuggingFaceM4/flickr30k/tree/6f2d7325c4141750b9d3707c0002fc89a0543584) | other | unverified; mirror; photos may require original source; API verified |
| TextVQA | Table 5 evaluation | [`facebook/textvqa@30a47cfa557c996f64903f01250799d453be6215`](https://huggingface.co/datasets/facebook/textvqa/tree/30a47cfa557c996f64903f01250799d453be6215) | CC BY 4.0 | 61 GB; source; API revision verified |
| IFEval | Table 5 evaluation | [`google/IFEval@966cd89545d6b6acfd7638bc708b98261ca58e84`](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84) | apache-2.0 | 3 MB; source; API verified |

## Build the training set

`python data/download.py --list` shows the available pinned raw-source downloads and the manual source steps. Those raw snapshots are not yet converted by this repository into the builder's canonical input. The raw-to-canonical conversion is still being ported. To rebuild the selected set now, supply canonical Parquet files under `data/sources/<source>/**/*.parquet`, or set `COORDPOINT_CORPUS` to the parent directory containing the same source subdirectories. The required subdirectories are `pixmo/points`, `cocount/train`, `fsc147/train`, `refcoco/refcoco_unc`, `refcoco/refcocoplus_unc`, `refcoco/refcocog_umd`, and `coco2017/unified`.

Each Parquet row must have `id`, `images`, `objects`, and `meta` columns. `images` is a one-photo list with image bytes and SHA256; `objects` supplies the labels, points or polygons; `meta` is JSON text containing upstream image ids such as `coco_image_id`. The builder selects from these rows and writes `data/output/training-50k/` by default. Inspect its options and then run the data check:

```bash
python data/build.py --help
pytest tests/test_data.py
```

**Evaluation-photo exclusion.** `build.py` skips evaluation photos by COCO image id across 2014 and 2017 and by file hash, then replaces excluded rows. The selected set contains 49,990 train and 5,555 validation rows. If you add a training source or an evaluation set, add its ids to `data/exclude/` and re-run `pytest tests/test_data.py`.

`data/manifests/` contains the rows `data/build.py` selects; per-source counts match Table 2 and Figure S1. `data/datacard.json` records their counts and id-list hashes. Source images stay with their owners.

## Evaluation sources

`python data/download.py --table3-masks-only --out data` obtains the PointArena masks used for the stored-answer Table 3 re-score. The original COCO downloads are at [cocodataset.org](https://cocodataset.org/#download). FSC-147 comes from its original project; VCR comes from [visualcommonsense.com](https://visualcommonsense.com/); TextOCR comes from [textvqa.org](https://textvqa.org/textocr/dataset/); BFCL comes from the [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html). Flickr30k images require authorized access through the original dataset route. Dataset and image terms remain with their owners.
