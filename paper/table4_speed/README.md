# Table 4: request time

From the repository root, run `python evaluate/speed/fit_request_time.py`, then `python paper/table4_speed/make_table.py`. The fit reads the stored timing records and writes `out/table4_speed/RESULT.json` by default. Set `COORDPOINT_OUT` for a separate output directory.

`stored_timings/moondream-3.1.jsonl.xz` is the reported Moondream 3.1 setting: 5.0 ms per added point and a 63 ms one-point request. The builder also prints the one-point split in Table 4 and the 16-point split in Table S8.
