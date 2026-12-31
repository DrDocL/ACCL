# Manifest status

`legacy_pair_split_70_15_15.json` is retained only to preserve the historical working artifact. It is not a valid document-level held-out manifest: documents overlap across all partitions. Do not cite it as satisfying the paper's held-out-test claim.

## Revision 1: real documents only

This is a new allocation, not an identification of the historical evaluation
cases. Do not reuse historical labels by rule name, scores, or fitted models.
The 90 additional authentic test documents are outside this 200-document core
split. They use the same two-rater annotation, third-review, and adjudication
protocol as the original real cohort; the eight public source entry points are
listed in [`docs/PROVENANCE.md`](../../docs/PROVENANCE.md). The internal
document-level working CSV is not included in the public repository. Both supervised trainers require these exact core document assignments and
reject legacy pair splits. Revision checkpoints use the subdirectory
`revision1-real200-v1` under the model directory. Fit fresh models before
evaluation; a clean split cannot certify earlier checkpoints.

| File | Description |
|---|---|
| `document_manifest.json` | Revision assignments for all 200 original real files |
| `heldout_split_70_15_15.json` | Revision allocation: 140 train / 30 val / 30 test |
| `document_index.jsonl` | Input with conservative blocks and frozen revision membership |
| `legacy_pair_split_70_15_15.json` | Legacy pair-level split (historical only; do not cite) |

## How to generate

The script validates the frozen assignments and exports the split without
resampling. Seed 42 records the original tie breaking. The allocation uses
no labels or scores. Known duplicates, related editions and flagged series
are blocked together. Each language has 70/15/15 documents. Each domain has
35 training documents and seven or eight in each evaluation partition.
The group lists are not document counts. Confirm residual family links
(especially patent priority) and split-specific fitting before using scores.
The historical pair split contains training rows for all 30 revised test IDs.

```bash
python scripts/generate_document_split.py data/manifests/document_index.jsonl data/manifests/heldout_split_70_15_15.json
python scripts/validate_split.py data/manifests/heldout_split_70_15_15.json
```
