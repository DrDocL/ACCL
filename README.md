# ACCL reproducibility package

This directory is the public-code release for the paper **Automatic Compliance Checking for Long Documents: Challenges and Visionary Pathways**.

## What is included

- `src/accl/`: evaluation adapters, diagnostic experiments, error analysis, training utilities, and synthetic document generation.
- `data/examples/`: a small, redistributable fixture for a quick end-to-end run.
- `data/manifests/`: document-disjoint repartition of the 200 original real documents and legacy split notes.
- `data/provenance/`: readme files with source identifiers for the real-document subsets; the eight public source entry points are listed in [`docs/PROVENANCE.md`](docs/PROVENANCE.md).
- `scripts/`: portable experiment runner, split generator, split validator, and release-audit entry points.
- `docs/`: data schema, provenance, annotation guidelines, [reproduction instructions](docs/REPRODUCIBILITY.md), and input requirements.
- `configs/`: path configuration and runtime defaults.

## Quick start

```bash
python -m pip install -e "."
python -B -m unittest discover -s scripts -p "check_*.py"
python -B scripts/audit_release.py
```

Run these checks in an activated Python 3.12 environment outside the repository. The tests use local fixtures and make no hosted calls. For a small example with voting output use `python scripts/run_experiment.py --type variant --methods DeLP --dataset-root data/examples`. The unscored structural example exercises the schema only.

Install the preprocessing extra when processing raw documents:

```bash
python -m pip install -e ".[preprocessing]"
```

Install the neural extra when running NeuralConflict or RAG retrieval:

```bash
python -m pip install -e ".[neural]"
```

Hosted-model experiments require an OpenAI-compatible endpoint and a valid credential. Export the environment variables in `.env.example` and select the desired method. Store credentials outside the repository.

## CLI utilities

```bash
accl data inspect
accl data index
accl exp list
accl exp run --type structural --methods DeLP --dataset-root data/examples
accl preprocess documents
accl preprocess rules
accl error extract --input outputs/run.json --output outputs/errors.jsonl
accl error aggregate --input outputs/errors.jsonl
```

## Data access

The paper reports 1,090 documents including 90 additional held-out real documents. The public real-only manifest is a repartition without a historical run binding. The complete allocation, approved case files, rule catalogue and trained checkpoints are external inputs. See [data access](docs/DATA.md), [source families](docs/PROVENANCE.md) and the [reviewed evaluation commands](docs/REPRODUCIBILITY.md). The general example runner does not switch to a study evaluation when a corpus root is set.

## License

Code is released under the MIT License in `LICENSE`. Third-party datasets, models, and hosted APIs retain their own terms.
