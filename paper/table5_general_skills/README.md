# Table 5 and supplementary Table S13

From the repository root, run `python paper/table5_general_skills/make_table.py`. The builder reads the saved general-skill grid, pointing scores, detection scores, and self-replay cells. Tool calls is the mean of the BFCL call and no-call sets, except cells the submitted tables mark as call set only.

Every BFCL cell is calculated from the integer right counts and totals in `results/bfcl_counts.json`, including the JSON answer-text re-read and self-replay rows. This file is produced by `evaluate/general_skills/bfcl_reread.py` from the original stored answers using `bfcl-eval==2026.3.23`; it records input hashes, while raw BFCL answers must be supplied separately. BFCL scores use unrounded set accuracies and round half up to one decimal; they are never calculated from stored rounded percentages.

The four specialist Detect cells are not CPU-rebuildable from this folder. The builder prints their submitted values, clearly marked as transcribed from Table 5. Three borderline one-decimal cells carry an explicit `display_score` from Table S13 alongside their stored source score.
