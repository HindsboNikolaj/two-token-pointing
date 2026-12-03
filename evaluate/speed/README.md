# Request-time measurement

From the repository root:

1. `python evaluate/speed/build_timing_photos.py --coco-val2017 <dir> --pointarena <dir> --out <dir>` creates the 40 measurement photos and two warm-ups. `timing_photos.json`, `timing_photos_sha256.tsv`, and `MANIFEST.sha256` describe the set.
2. `bash evaluate/speed/run_timing.sh` times one configuration at a time. `time_vllm_requests.py` and `time_moondream.py` are the clients. Model weights and the timing photos are required.
3. `python evaluate/speed/fit_request_time.py` fits the stored records on CPU. `python paper/table4_speed/make_table.py` prints Table 4 and Table S8 from the fit.
