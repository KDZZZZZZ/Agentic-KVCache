# Expanded six-transition workloads

Each XL pack keeps the original 64 calibration sessions, predictor values and transfer-cost scenario from `experiments/redesign/data`. The generator checks all original calibration and test records against the source extraction before expanding the test pool. It takes the first eligible six consecutive transitions per session using the original freeze code. A seeded SHA-256 ordering selects the prefix used at each concurrency. Every session occurs once within its pack.

| Dataset | Eligible | Calibration | Test | Previously tested | Newly included in test |
| --- | ---: | ---: | ---: | ---: | ---: |
| TraceLabXL | 1,190 | 64 | 803 | 128 | 675 |
| FreeInferenceXL | 676 | 64 | 612 | 128 | 484 |

TraceLab excludes all 387 eligible sessions from the seven calibration developers from evaluation, including 323 unused sessions. The test pack spans 31 other developers. This limits distinct-session concurrency to 803. TraceLab projects pages from token counts and cannot verify token identity.

FreeInference keeps the original exclusion of 48 archive session IDs before eligibility filtering. Its test pack excludes the calibration sessions. The extraction does not establish developer separation. Its page unit is a 16-token chained block, unlike TraceLab's projected 64-token page.

The two original test splits are combined with additional sessions. Treat results as larger replays of the same sources. They reuse all 128 original test sessions per dataset, and prefixes at different concurrency levels overlap. Service durations remain proxies. The packs contain no duplicated calibration rows to support higher concurrency.

## Rebuild from the repository root

Use the original redesign Python environment with PyArrow and requests. The fetcher verifies each pinned source SHA-256. The generator checks those hashes again and verifies the parent pack checksums. Each output manifest records source and output hashes.

```sh
python experiments/redesign/data/fetch_sources.py ../.cache/kv-agent-lab --only syfi_coding_trace.jsonl.gz free-2026-05-24_2026-05-30.parquet free-2026-05-31_2026-06-06.parquet free-2026-06-07_2026-06-13.parquet free-2026-06-14_2026-06-20.parquet
python experiments/lab/datasets/expanded.py --raw ../.cache/kv-agent-lab
python experiments/lab/datasets/test_expanded.py
```
