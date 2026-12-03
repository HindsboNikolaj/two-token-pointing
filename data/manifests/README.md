# Data manifests

`build.py` writes one TSV for each training source after selection. Each row records the source record ID, selected split, and image SHA256. These are the rows `data/build.py` selects; per-source counts match Table 2 and Figure S1. The split and image key allow comparison with `data/datacard.json` and a local rebuild.

The three `eval_*.tsv` files list 782 PointArena items, 365 PixMo-Points evaluation items, and 500 COCO absent evaluation items. They contain public record identifiers and, for COCO absent, the image ID and absent class. Source photos remain with their dataset owners.

`self_replay_prompts.tsv` lists the 17,205 prompts selected for self-replay. Each `public_id` combines the dataset name, a source key, and the first 16 hex digits of the prompt SHA256. The source key is the upstream record ID where present, the COCO image ID for COCO photos, the source image filename stem for other photos, or the dataset row index for text-only sources. No local path or private run identifier is included.
