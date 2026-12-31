# Corpus schema

## Document record

Required fields: `document_id`, `language`, `domain`, `source_type`, and `text` (or a structured `sections` representation). Recommended fields include `source_identifier`, `source_url`, `retrieved_at`, `license`, `checksum_sha256`, `blueprint_id`, and `partition`.

## Rule record

Required fields: `rule_id`, `rule_content`, `deontic_type`, and `language`. Recommended fields include `evidence_nodes`, `dependency_signature`, `exceptions`, `overrides`, and `source_identifier`.

## Annotation record

Use document_id, rule_id, stage, evidence locations and reviewed verdict. Preserve anonymous initial votes, referral stage and adjudication separately. See [annotation guidelines](ANNOTATION_GUIDELINES.md). For synthetic records preserve target status, validation outcome and final text-grounded label independently.

## External allocation

Use a JSON object with an allocation array. Rows have a globally unique document_id, cohort (core, additional or synthetic), split (train, val or test) and cell. A cell joins Chinese or English and Annual, Building, Legal or Technical with a slash. Technical denotes patents. Preserve source and generation group IDs separately for overlap checks. See [cohort counts](DATA.md).

## External catalogue and screening

Export the historical register as UTF-8 CSV with unique rule_id, cell, sha256 of exact UTF-8 rule text, background (0 or 1) and register_id (local r0 through r31 for English building codes). Supply the historical screening flags alongside the register. The 408 entries include 43 background entries and 32 English building entries with eight overlapping exclusions, leaving 341 main candidates.

The separate English building wording set comprises r6, r9, r10, r13, r18, r20, r24 and r28. The two recommendations r10 and r20 are scored on satisfaction. Figures 3, 4 and 11 draw English building checks only from these eight criteria. Figures 3 and 11 require a documented structural dependency. Figure 4 requires an eligible evidence pair. Figure 5 and Table S7 use all eight criteria. Figure 6 and Tables S8A and S8B include the wording benchmark. Table S8C excludes it. Keep this set separate from the main agreement and referral analyses.

Reviewed rules have id, version (the digest), desc (exact text), eligible and violation (boolean). Include structural_dependency=true for eligible English building structural checks. Use verified judgments only. See [task inputs](REPRODUCIBILITY.md).
