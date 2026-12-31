# Data access, layout, and licensing

The evaluation corpus contains real and synthetic strata. Raw third-party real documents are not redistributed in this repository. Users must obtain them from the original providers under the applicable access conditions and licenses.

Expected external layout:

```text
CLIMB_ROOT/
  raw_data/
  processed_data/
  processed_rule/
  annotated_data/
  generated_doc/
  generated_data/
```

Each language/domain subtree uses document identifiers that remain stable across processed documents, rules, annotations, and manifests. See `DATA_SCHEMA.md` for the normalized release schema and `PROVENANCE.md` for source families.

The public repository should contain stable source URLs or identifiers, metadata, checksums where redistribution permits, and retrieval dates. A local absolute path is not provenance and must never be committed.

## Cohorts and allocations

The original 1,000 documents comprised 200 real and 800 synthetic documents. The revision adds 90 real test documents, for 1,090 in total. The examples and timing workload are separate.

| Cohort | Train | Validation | Test |
|---|---:|---:|---:|
| Original real | 140 | 30 | 30 |
| Synthetic | 560 | 120 | 120 |
| Additional real | 0 | 0 | 90 |
| Total | 700 | 150 | 240 |

Each language and domain cell contributes 15 real and 15 synthetic test documents before eligibility screening. The public real-only allocation is document-disjoint and has historical_run_binding=false. All 30 of its test IDs also occur in the legacy pair-level training partition. Keep the versions separate. This comparison alone cannot identify which documents entered an earlier trained model.

For a full run, supply the authorized allocation and corresponding inputs described in [the schema](DATA_SCHEMA.md). Keep source groups and blueprint IDs where known. The allocation check validates sizes and document IDs. Independent source counts are incomplete, so the reported changes are descriptive.
