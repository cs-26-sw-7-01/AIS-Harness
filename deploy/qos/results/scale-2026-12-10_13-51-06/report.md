# Scaling experiment 2026-12-10T13:51:06

Pipeline: ablation `qos` ({"qdrant_collection": "sql_queries_qos", "similarity_threshold": 0.65, "candidate_limit": 25, "jev_timeout_secs": 30, "jev_min_confidence": 0.7, "validate": false, "sql_generation": "plan", "cache": true}). LLM: claude-sonnet-5-5. Questions: 210 from golden sets A and B, at random. Each user pauses 10-30 s between questions. Steps of 300 s, the first 60 s of each not counted. Started from an empty template cache. Database round trip from a backend pod: 70.64 ms (median).

| copies | users | answers/s | failed | reused | p50 | p95 | p99 | reused p95 | new p95 | DB wait p95 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 0.45 | 0.0% | 48.6% | 1.48 s | 2.83 s | 4.15 s | 0.45 s | 3.71 s | 0.00 ms |
| 1 | 25 | 1.20 | 0.0% | 80.5% | 0.35 s | 3.17 s | 6.81 s | 1.45 s | 4.55 s | 0.00 ms |
| 1 | 50 | 2.44 | 0.0% | 84.2% | 0.35 s | 2.82 s | 6.61 s | 1.11 s | 4.40 s | 0.00 ms |
| 1 | 100 | 4.70 | 0.6% | 82.7% | 0.35 s | 2.65 s | 6.86 s | 1.14 s | 3.40 s | 0.00 ms |
| 1 | 200 | 9.38 | 1.9% | 82.3% | 0.36 s | 2.61 s | 5.54 s | 1.09 s | 3.23 s | 0.00 ms |
| 1 | 400 | 18.20 | 2.3% | 82.9% | 0.89 s | 4.14 s | 6.19 s | 3.56 s | 5.92 s | 40.00 ms |
| 3 | 10 | 0.47 | 0.0% | 46.9% | 1.60 s | 3.03 s | 5.60 s | 0.49 s | 3.33 s | 0.00 ms |
| 3 | 25 | 1.18 | 0.7% | 83.2% | 0.35 s | 2.83 s | 6.78 s | 1.31 s | 3.94 s | 0.00 ms |
| 3 | 50 | 2.43 | 0.7% | 84.6% | 0.34 s | 2.64 s | 5.63 s | 0.69 s | 3.50 s | 0.00 ms |
| 3 | 100 | 4.70 | 1.8% | 82.1% | 0.33 s | 2.40 s | 6.51 s | 0.75 s | 3.34 s | 0.00 ms |
| 3 | 200 | 9.47 | 2.4% | 81.1% | 0.32 s | 2.26 s | 3.31 s | 0.55 s | 2.88 s | 0.00 ms |
| 3 | 400 | 18.43 | 3.2% | 78.3% | 0.33 s | 2.29 s | 3.10 s | 0.58 s | 2.92 s | 0.00 ms |
| 6 | 10 | 0.46 | 0.0% | 45.5% | 1.67 s | 3.60 s | 5.47 s | 0.47 s | 3.73 s | 0.00 ms |
| 6 | 25 | 1.17 | 1.1% | 83.0% | 0.37 s | 3.21 s | 6.84 s | 1.30 s | 4.32 s | 0.00 ms |
| 6 | 50 | 2.40 | 1.7% | 86.6% | 0.35 s | 2.33 s | 5.83 s | 1.13 s | 3.24 s | 0.00 ms |
| 6 | 100 | 4.70 | 1.8% | 86.0% | 0.34 s | 2.13 s | 5.33 s | 1.18 s | 3.25 s | 0.00 ms |
| 6 | 200 | 9.42 | 2.5% | 83.8% | 0.33 s | 2.16 s | 3.29 s | 1.16 s | 2.80 s | 0.00 ms |
| 6 | 400 | 18.51 | 3.5% | 83.6% | 0.32 s | 2.13 s | 3.26 s | 0.84 s | 2.94 s | 0.00 ms |

QR5: p95 at most 10 s for reused templates and 30 s for new plans. QR6: QR5 met at 10 users, under 1% failed. Means over the repeats; summary.csv has every repeat.
