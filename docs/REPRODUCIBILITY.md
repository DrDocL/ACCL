# Reproducing the revision diagnostics

## Scope and installation

Use Python 3.12 and install the package from the repository root. The basic installation supports the offline checks and symbolic evaluation. Install `python -m pip install -e ".[neural]"` for neural models, local model tokenizers or retrieval. Keep caches, private inputs, credentials and run outputs outside the release.

The public examples exercise code paths. A structural run on `document_alpha` has no reviewed binary rules, so its six rows have zero valid rules and undefined F1. The separate timing command generates a controlled workload. Neither path reads the study cohort. Setting `CLIMB_ROOT` supplies a data location only. The public tree contains no historical score CSVs or figure-rendering bundle.

## Required external inputs

See [data access](DATA.md), [schema](DATA_SCHEMA.md) and [annotation guidelines](ANNOTATION_GUIDELINES.md). The commands below use filenames for inputs supplied by the researcher. Obtain authorized versions from the data holders. The full allocation, historical rule register with screening flags, approved wordings, adjudications, mask sets, symbolic groundings, private weights and provider logs are outside this release. Summary counts cannot reconstruct them. Check file hashes and run identifiers against the original records before attributing a rerun to an earlier evaluation.

```bash
python scripts/revision.py manifest allocation.json
python scripts/revision.py catalog catalog.csv
python scripts/run_reviewed_cases.py cases.jsonl decisions.jsonl --method DeLP --task structure --catalog catalog.csv
python scripts/revision.py diagnostics decisions.jsonl
```

Use a fresh output file and one method, task and source per summary. Keep the JSONL decision records. Provide `--allow-hosted` for Qwen-Plus, RAG-Compliance or the verifier comparison only when the input can be sent to the endpoint. Calls can incur charges. Export environment variables shown in `.env.example`. Use the complete chat-completions URL in `LLM_API_BASE`. Archive the command, commit, environment lock file, time, endpoint region, request and response model IDs, decoding settings, seeds, hashes of inputs, checkpoints and tokenizer files, and all exclusions.

## Methods and repetitions

- The Qwen profile requests `qwen3.5-plus-2026-02-15`, non-thinking mode, temperature 0, top-p 0.1 and at most 4,096 output tokens. Use a compatible endpoint and verify its returned model ID. The full-document input reserves output space within one million tokens. A smaller paired `prompt_limit` includes the chat template and all metadata. Whole middle sections are removed when necessary. Supply a local tokenizer directory through `local_tokenizer` or `ACCL_LOCAL_TOKENIZER`.
- Use three separately trained NeuralConflict checkpoints for Figures 3, 4 and 11. Supply `--seed-root` with one trusted model directory per integer seed, named by that seed. Use the same encoder and classifier for each paired comparison within a seed. The current span path pools node embeddings and passes them with the rule embedding to a binary classifier at 0.5. Earlier within-case similarity thresholds gave a degenerate outcome for two nodes. Keep earlier outputs separate. Document-prefix training and pooled-passage evaluation use different inputs.
- DeLP uses one deterministic run per input. S2 (DeLP-Hierarchy) combines hierarchy and cross-reference relations. The fixed-budget structural comparison below needs compiled, mask-specific clauses in addition to text.
- Each JSONL line represents one repetition. Supply `document_id`, `source` (real or synthetic), `cell`, `rules`, `repeat`, and for paired diagnostics `instance_id`. Match 32 input instances per document across conditions. Supply three separate hosted calls or three NeuralConflict seeds per instance and condition. Each RAG repetition runs retrieval and verification together. A repeat is independent of the instance identifier.
- The current summary averages valid repeat scores within an instance and retains only jointly defined arms. It averages within documents, weights documents equally in each language/domain cell and gives all eight cells equal weight for complete structural summaries. Differences are descriptive. F1 uses violations or unmet criteria as positives. Two empty violation sets give undefined F1. For comparisons across levels or methods, intersect valid versioned decisions first and recompute counts. Never treat calls as independent documents.

## Reviewed tasks

### Structure and ablation

For `--task structure`, supply `document_text`, `trace_artifacts.section_structure` partitioning the text with string node_id and half-open char_start and char_end offsets, and `trace_artifacts.links` containing source, target and type (parent, predecessor or reference). Parent edges point from child to parent. Use a mask with id and zero-based retained_edge_indices. Mode `edges_only` preserves text. Mode `fragmentation` also removes headings listed in removed_headings up to each heading_end. Verify actual retention and input hashes.

The Base, Topo and displaced arms share input and limits. Use zero-based permutations within each document. Supply the actual assignments from each run.

- DeLP uses `delp_limits` for facts, predicate_types and auxiliary clauses. Supply `delp_topology` and `displaced_delp_topology` with groundings and auxiliary clauses (id, head, body and optional negated flag). The historical twelve clauses require the original compiler records. `target_order` reassigns targets of retained non-linear relations.
- NeuralConflict uses `section_budget` and `token_limit`. Its `section_order` defines the ordering for cyclic displacement of bias within the selected window when a full-document mapping would leave that window. Otherwise the mapping applies directly. Qwen uses `section_order` to assign metadata to other sections while preserving body order.
- RAG uses 512-token windows with 64-token overlap within sections. Supply `rag_protocol` with local_tokenizer (fast tokenizer with chat template), evidence_limit and prompt_limit. For distinct width limits provide limits_by_width with keys "5" and "8". Both widths use the top ten candidates and five seeds. Topo keeps the first k minus three hits and fills from linked candidates, backfilling by text rank. The control rotates cues by one position. Record optional required_packet_ids as sectionID:zeroBasedChunkIndex for coverage checks. The primary contrast uses width five. The legacy variable-width expansion in `run_rag_controls.py --original` is separate. The script accepts already masked inputs with retained_links, rho_T and mask_id.
- For `--task ablation`, provide `views` keyed Full, L+H, L+R and L with separate texts, offsets and retained links. Reuse the same Full decisions for the contrasts. Use the four-way common validity mask and RAG width five.

### Span and verifier sensitivity

For `--task span`, supply one eligible application with `pair_id`, two distinct `evidence_nodes`, `trace_artifacts.evidence_texts` and `trace_artifacts.chapters` keyed by those nodes. Each chapter has a sequence and integer index. Numbering resets start a new sequence. The gap is the absolute difference in chapter indices minus one and must be positive. Each pair inherits its application's reference. The separate source review has a different unit. Character start ranges from the legacy importers cannot supply chapter gaps.

For RAG, supply the recorded packet pool as trace_artifacts.retrieval_candidates, a mapping from packet IDs to text. Use the same ID space for required nodes. Each repetition ranks the full supplied pool and verifies the top five. A retrieved node may still lack the required excerpt. Inspect delivery before assigning E14.

Use binary_correct. Invalid verdicts are null. Average exact spans within documents in bins [0,2), [2,5), [5,9) and [9,infinity), then average documents. The endpoint loss subtracts the last bin from the first in points. Three-chapter display windows start at 0, 3, 6 and so on. Bands use the standard deviation across documents. Exact-span summaries return distinct document counts for weighting descriptive fits. Optional tokenizer_json and tokenizer_id measure intervening tokens after packing. Missing or separately encoded evidence has no joint input distance.

For Table S3, use `--task verifier --method RAG-Compliance --allow-hosted` with the pair fields above and `frozen_packets[rule_id]` containing ordered selected IDs, final evidence text and its UTF-8 sha256. The same packed prompt goes to Qwen and Gemini 2.5 Pro. Retain the pairing and use equal document weights for accuracy.

### Wordings, errors and timing

```bash
python scripts/revision.py wordings inputs --catalog catalog.csv --method DeLP > votes.jsonl
python scripts/revision.py votes votes.jsonl
python scripts/revision.py errors reviewed_errors.jsonl
python scripts/run_experiment.py --type scalability --methods DeLP
```

Use UTF-8 JSONL. Each row of `inputs/approved_wordings.jsonl` contains document_id, cell, source, rule_id, original, paraphrases, approved=true, a binary compliant reference and trace_artifacts.fixed_evidence. Include ordered template_ids for symbolic recovery and representations for hosted cosine distances when available. RAG uses the same final evidence for all wordings. Invalid replies are counted separately. Unanimity counts groups, accuracy counts votes, and RAG sensitivity averages document minority fractions. Ties split the group confusion contribution equally. UC+ and UC− distinguish compliant and violating references. Keep pooled, document-weighted and equal-stratum estimates separate. The paper reports 1,972 groups and 7,835 votes for real documents and 2,452 groups and 9,754 votes for synthetic documents per method. The summaries use observed inputs and report excluded groups and invalid votes.

Reviewed error rows contain method, domain and reviewed_category. Figure 7 allocates 50 slots per method and domain by largest remainder with the disclosed tie choices. Raw errors remain separate. E14 names a verifier decision error. The older llm_reasoning_error key remains readable.

Figure 8 uses a separate synthetic workload at 50, 100, 150 and 200 page equivalents. Direct timers separate fact preparation, encoding, tokenization or indexing from reasoning, similarity scoring, API latency or retrieval plus verification. These queries need no reference labels. Local peak RSS uses the platform-native resource unit where available. Qwen reports prompt tokens. Archive individual runs separately from historical measurements.
