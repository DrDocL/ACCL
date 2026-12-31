"""
Rule-Based Annotation Module with Rule Batching.
Enhanced with:
1. 10 retry attempts with error feedback
2. Missing entry detection and incremental update
3. Insert results at correct positions
"""

import os
import json
import logging
import re
import math
import tempfile
from accl.synthetic_generation.settings import (
    PROCESSED_DATA_DIR,
    PROCESSED_RULE_DIR,
    ANNOTATED_DATA_DIR,
    LANGUAGES,
    CATEGORIES,
    MAX_TOKENS_PER_REQUEST,
    SAFETY_MARGIN,
    MIN_SEGMENT_LENGTH,
    COMPLIANCE_STRICT_MODE,
    SEGMENT_TARGET_SIZE,
    LLM_JSON_RETRY_MAX,
    MIN_SEGMENTS_PER_DOC,
    MAX_SEGMENTS_PER_DOC,
    RULES_PER_BATCH,
    MAX_RULE_CHARS_PER_RULE,
    MAX_BATCH_PROMPT_CHARS
)
from accl.synthetic_generation.llm_client import LLMClient
from accl.synthetic_generation.llm_config import get_stage1_batch_prompt, get_stage2_batch_prompt
from accl.synthetic_generation.token_counter import TokenCounter
from tqdm import tqdm

logger = logging.getLogger("CLIMB_Annotation")

class RuleBatchedAnnotator:
    """
    Annotate documents with rule batching for efficiency.
    """

    def __init__(self):
        self.llm_clients = {
            "Chinese": LLMClient("Chinese"),
            "English": LLMClient("English")
        }
        self.cache = self._load_cache()
        self.stats = {
            'stage1_calls': 0,
            'stage2_calls': 0,
            'total_calls': 0,
            'rules_processed': 0
        }

    def _load_cache(self):
        """Load annotation cache."""
        from accl.synthetic_generation.settings import CACHE_FILE
        if os.path.exists(CACHE_FILE):
            try:
                with open(CACHE_FILE, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                pass
        return {}

    def _save_cache(self):
        """Save annotation cache."""
        from accl.synthetic_generation.settings import CACHE_FILE
        try:
            with open(CACHE_FILE, 'w', encoding='utf-8') as f:
                json.dump(self.cache, f, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")

    def _write_jsonl_atomic(self, file_path, header, records):
        """Atomically write JSONL file to avoid partial writes on interruption."""
        parent_dir = os.path.dirname(file_path)
        fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".jsonl", dir=parent_dir)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                f.write(json.dumps(header, ensure_ascii=False) + '\n')
                for record in records:
                    f.write(json.dumps(record, ensure_ascii=False) + '\n')
            os.replace(tmp_path, file_path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
            raise

    def load_rules(self, language, category):
        """Load split rules from processed_rule directory."""
        rule_path = os.path.join(
            PROCESSED_RULE_DIR,
            language,
            category,
            f"{language}_{category}_regulation_rules.jsonl"
        )

        if not os.path.exists(rule_path):
            logger.warning(f"Rule file not found: {rule_path}")
            return []

        rules = []
        try:
            with open(rule_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        rules.append(json.loads(line))
        except Exception as e:
            logger.error(f"Failed to load rules: {e}")

        logger.info(f"Loaded {len(rules)} rules from {rule_path}")
        return rules

    def load_existing_annotation(self, doc_id, language, category):
        """
        Load existing annotation file and check for missing entries.

        Returns:
            tuple: (existing_results, missing_rule_ids, all_rule_ids)
        """
        output_dir = os.path.join(ANNOTATED_DATA_DIR, language, category)
        output_file = os.path.join(output_dir, f"{doc_id}_rule_batched_annotation.jsonl")

        if not os.path.exists(output_file):
            return None, None, None

        existing_results = []
        existing_rule_ids = set()

        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                # First line is summary
                summary_line = f.readline()
                if summary_line:
                    summary = json.loads(summary_line)

                # Rest are rule results
                for line in f:
                    if line.strip():
                        result = json.loads(line)
                        rule_id = result.get('rule_id')
                        if rule_id:
                            existing_results.append(result)
                            existing_rule_ids.add(rule_id)
        except Exception as e:
            logger.error(f"Failed to load existing annotation: {e}")
            return None, None, None

        logger.info(f"Loaded {len(existing_results)} existing annotations for {doc_id}")

        return existing_results, existing_rule_ids, summary



    def load_document(self, doc_id, language, category):
        """Load document content."""
        doc_path = os.path.join(
            PROCESSED_DATA_DIR,
            language,
            category,
            "doc",
            f"{doc_id}.jsonl"
        )

        if not os.path.exists(doc_path):
            logger.warning(f"Document not found: {doc_path}")
            return None

        try:
            with open(doc_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        content = data.get('content', '')
                        logger.info(f"Loaded document {doc_id}: {len(content)} characters")
                        return content
        except Exception as e:
            logger.error(f"Failed to load document: {e}")

        return None

    def calculate_target_segments(self, doc_length):
        """Calculate target number of segments based on document length."""
        base_count = doc_length / SEGMENT_TARGET_SIZE
        target_count = math.ceil(base_count) if base_count > 0 else 1

        if target_count < MIN_SEGMENTS_PER_DOC:
            target_count = MIN_SEGMENTS_PER_DOC
        if target_count > MAX_SEGMENTS_PER_DOC:
            target_count = MAX_SEGMENTS_PER_DOC

        logger.info(f"Segment calculation: {doc_length} chars / {SEGMENT_TARGET_SIZE} = {base_count:.2f} → {target_count} segments")
        return target_count

    def extract_segments(self, doc_content, target_segments=None):
        """Extract document segments. Direct character-based splitting."""
        if not doc_content:
            return []

        doc_length = len(doc_content)

        if target_segments is None:
            target_segments = self.calculate_target_segments(doc_length)

        segments = []
        actual_segment_size = doc_length // target_segments

        logger.info(f"Splitting document into {target_segments} segments, ~{actual_segment_size} chars each")

        for i in range(target_segments):
            start_pos = i * actual_segment_size
            end_pos = doc_length if i == target_segments - 1 else (i + 1) * actual_segment_size

            segment_content = doc_content[start_pos:end_pos]

            segments.append({
                "segment_id": f"seg_{i+1:03d}",
                "content": segment_content,
                "full_content": segment_content,
                "location": f"Chars {start_pos}-{end_pos}",
                "char_count": len(segment_content),
                "start_pos": start_pos,
                "end_pos": end_pos
            })

        # Print segment details
        logger.info("\n" + "=" * 100)
        logger.info("Segment Details")
        logger.info("=" * 100)
        logger.info(f"{'Segment ID':<15} {'Chars':<12} {'Location'}")
        logger.info("-" * 100)

        for seg in segments:
            logger.info(f"{seg['segment_id']:<15} {seg['char_count']:<12} {seg['location']}")

        logger.info("=" * 100 + "\n")

        return segments

    def create_rule_batches(self, rules):
        """Split rules into batches for efficient processing."""
        batches = []
        current_batch = []
        current_batch_chars = 0

        for rule in rules:
            rule_chars = len(rule.get('rule_content', ''))

            if (len(current_batch) >= RULES_PER_BATCH or
                current_batch_chars + rule_chars > MAX_BATCH_PROMPT_CHARS):
                if current_batch:
                    batches.append(current_batch)
                    logger.info(f"Created rule batch {len(batches)}: {len(current_batch)} rules, {current_batch_chars} chars")
                current_batch = []
                current_batch_chars = 0

            current_batch.append(rule)
            current_batch_chars += rule_chars

        if current_batch:
            batches.append(current_batch)
            logger.info(f"Created rule batch {len(batches)}: {len(current_batch)} rules, {current_batch_chars} chars")

        logger.info(f"Total rule batches: {len(batches)} (from {len(rules)} rules, {RULES_PER_BATCH} rules/batch)")
        return batches

    def stage1_analyze_segment_batch(self, segment, rules_batch, language, doc_id):
        """
        【Stage 1】Analyze one segment against a batch of rules.
        Cache contains full analysis with evidence.
        """
        client = self.llm_clients.get(language)
        if not client:
            return None

        # Check cache
        rule_ids = "_".join([r['rule_id'] for r in rules_batch])
        cache_key = f"{doc_id}_stage1_{segment['segment_id']}_{rule_ids}"

        if cache_key in self.cache:
            logger.debug(f"Stage1 cache hit for {cache_key}")
            return self.cache[cache_key]

        # Required fields
        required_fields = ['segment_id', 'rule_analyses']

        # Generate prompt
        prompt = get_stage1_batch_prompt(
            language,
            segment['segment_id'],
            segment['content'],
            segment['location'],
            rules_batch
        )

        logger.info(
            f"Stage1 Batch Prompt: {len(prompt)} chars, {len(rules_batch)} rules, segment={segment['char_count']} chars")

        # Call LLM with 10 retries and error feedback
        result = client.call_with_json_parse(
            prompt,
            retry_times=LLM_JSON_RETRY_MAX,
            required_fields=required_fields
        )

        if result:
            # Add metadata
            result['document_id'] = doc_id
            result['segment_char_count'] = segment['char_count']
            result['segment_location'] = segment['location']
            result['rules_in_batch'] = len(rules_batch)

            # Ensure each rule analysis has all required fields
            for analysis in result.get('rule_analyses', []):
                if 'evidence' not in analysis:
                    analysis['evidence'] = ''
                if 'analysis' not in analysis:
                    analysis['analysis'] = ''
                if 'confidence' not in analysis:
                    analysis['confidence'] = 'unknown'
                if 'relevance_score' not in analysis:
                    analysis['relevance_score'] = 0.0

            # Cache (contains full analysis with evidence)
            self.cache[cache_key] = result
            self._save_cache()

            # Stats
            self.stats['stage1_calls'] += 1
            self.stats['total_calls'] += 1
            self.stats['rules_processed'] += len(rules_batch)

            # Validate result count
            analyses_count = len(result.get('rule_analyses', []))
            if analyses_count != len(rules_batch):
                logger.warning(f"Stage1 result mismatch: expected {len(rules_batch)} rules, got {analyses_count}")

            logger.info(f"Stage1 {segment['segment_id']}: {analyses_count}/{len(rules_batch)} rules analyzed")
        else:
            logger.error(f"Stage1 {segment['segment_id']}: Failed after {LLM_JSON_RETRY_MAX} retries")

        return result

    def stage2_consolidate_batch(self, rules_batch, stage1_results, language, doc_id):
        """
        【Stage 2】Consolidate results for a batch of rules.
        """
        client = self.llm_clients.get(language)
        if not client:
            return None

        # Check cache
        rule_ids = "_".join([r['rule_id'] for r in rules_batch])
        cache_key = f"{doc_id}_stage2_{rule_ids}"

        if cache_key in self.cache:
            logger.debug(f"Stage2 cache hit for {cache_key}")
            return self.cache[cache_key]

        # Prepare summary
        stage1_summary = self._format_stage1_results_for_stage2(stage1_results, rules_batch)

        # Required fields
        required_fields = ['rule_determinations']

        # Generate prompt
        prompt = get_stage2_batch_prompt(
            language,
            rules_batch,
            stage1_summary
        )

        logger.info(f"Stage2 Batch Prompt: {len(prompt)} chars, {len(rules_batch)} rules")

        # Call LLM with 10 retries and error feedback
        result = client.call_with_json_parse(
            prompt,
            retry_times=LLM_JSON_RETRY_MAX,
            required_fields=required_fields
        )

        if result:
            result['document_id'] = doc_id
            result['language'] = language
            result['rules_in_batch'] = len(rules_batch)

            # Enforce strict mode
            result = self._enforce_strict_mode_batch(result, stage1_results, rules_batch)

            # Cache
            self.cache[cache_key] = result
            self._save_cache()

            # Stats
            self.stats['stage2_calls'] += 1
            self.stats['total_calls'] += 1

            # Validate result count
            determinations_count = len(result.get('rule_determinations', []))
            if determinations_count != len(rules_batch):
                logger.warning(f"Stage2 result mismatch: expected {len(rules_batch)} rules, got {determinations_count}")

            logger.info(f"Stage2: {determinations_count}/{len(rules_batch)} rules consolidated")
        else:
            logger.error(f"Stage2: Failed after {LLM_JSON_RETRY_MAX} retries")

        return result

    def _format_stage1_results_for_stage2(self, stage1_results, rules_batch):
        """Format stage 1 results for stage 2 prompt."""
        rule_results = {r['rule_id']: [] for r in rules_batch}

        for seg_result in stage1_results:
            if not seg_result:
                continue

            seg_id = seg_result.get('segment_id', 'unknown')
            analyses = seg_result.get('rule_analyses', [])

            for analysis in analyses:
                rule_id = analysis.get('rule_id')
                if rule_id in rule_results:
                    rule_results[rule_id].append({
                        'segment_id': seg_id,
                        'is_relevant': analysis.get('is_relevant', False),
                        'compliance': analysis.get('individual_compliance', 'unknown'),
                        'confidence': analysis.get('confidence', 'unknown'),
                        'evidence': analysis.get('evidence', 'N/A')[:100]
                    })

        summary_lines = []
        for rule_id, results in rule_results.items():
            summary_lines.append(f"[Rule: {rule_id}]")
            for i, r in enumerate(results, 1):
                summary_lines.append(
                    f"  Segment {i}: {r['segment_id']}, "
                    f"Relevant={r['is_relevant']}, Compliance={r['compliance']}, "
                    f"Confidence={r['confidence']}"
                )
            summary_lines.append("")

        return "\n".join(summary_lines)

    def _enforce_strict_mode_batch(self, stage2_result, stage1_results, rules_batch):
        """Enforce strict mode for batch results."""
        if not stage2_result or 'rule_determinations' not in stage2_result:
            return stage2_result

        rule_stage1_results = {r['rule_id']: [] for r in rules_batch}

        for seg_result in stage1_results:
            if not seg_result:
                continue
            seg_id = seg_result.get('segment_id', 'unknown')
            for analysis in seg_result.get('rule_analyses', []):
                rule_id = analysis.get('rule_id')
                if rule_id in rule_stage1_results:
                    rule_stage1_results[rule_id].append({
                        'segment_id': seg_id,
                        'compliance': analysis.get('individual_compliance', '')
                    })

        for det in stage2_result.get('rule_determinations', []):
            rule_id = det.get('rule_id')
            if rule_id not in rule_stage1_results:
                continue

            compliant_count = 0
            non_compliant_count = 0

            for seg_result in rule_stage1_results[rule_id]:
                if seg_result['compliance'] == 'compliant':
                    compliant_count += 1
                elif seg_result['compliance'] == 'non_compliant':
                    non_compliant_count += 1

            if 'stage2_consolidation' in det:
                det['stage2_consolidation']['compliant_segments'] = compliant_count
                det['stage2_consolidation']['non_compliant_segments'] = non_compliant_count

            if COMPLIANCE_STRICT_MODE:
                if non_compliant_count > 0:
                    final_status = 'non_compliant'
                    reason = f"严格模式：{non_compliant_count} 个片段不合规"
                else:
                    final_status = 'compliant'
                    reason = f"严格模式：所有 {compliant_count} 个片段均合规"

                det['final_determination'] = {
                    'compliance_status': final_status,
                    'determination_basis': 'strict_mode_code_enforced',
                    'reason': reason
                }

        return stage2_result

    def annotate_document(self, doc_id, language, category, incremental=False):
        """
        Annotate a document with rule batching.

        Args:
            incremental: If True, only process missing rules and insert at correct positions
        """
        # Load document
        doc_content = self.load_document(doc_id, language, category)
        if not doc_content:
            return []

        # Load rules
        all_rules = self.load_rules(language, category)
        if not all_rules:
            return []

        # Check for missing rules (incremental mode)
        existing_results = None
        rules_to_process = all_rules
        all_rule_ids_ordered = [r['rule_id'] for r in all_rules]

        if incremental:
            existing_results, missing_rules, all_rule_ids_ordered = self.check_missing_rules(
                doc_id, language, category, all_rules
            )

            if existing_results is not None and not missing_rules:
                logger.info(f"✅ All rules already annotated for {doc_id}, skipping")
                return existing_results

            if missing_rules:
                logger.info(f"📝 Incremental mode: processing {len(missing_rules)} missing rules")
                rules_to_process = missing_rules
            else:
                logger.info(f"📝 New annotation: processing all {len(all_rules)} rules")

        # Create segments
        target_segments = self.calculate_target_segments(len(doc_content))
        segments = self.extract_segments(doc_content, target_segments)

        # Create rule batches
        rule_batches = self.create_rule_batches(rules_to_process)

        # Estimate calls
        estimated_stage1_calls = len(segments) * len(rule_batches)
        estimated_stage2_calls = len(rule_batches)
        estimated_total = estimated_stage1_calls + estimated_stage2_calls

        logger.info(f"\n{'='*80}")
        logger.info(f"Annotation Plan for {doc_id}")
        logger.info(f"{'='*80}")
        logger.info(f"Document: {len(doc_content)} chars → {len(segments)} segments")
        logger.info(f"Rules: {len(rules_to_process)} → {len(rule_batches)} batches ({RULES_PER_BATCH} rules/batch)")
        logger.info(f"Estimated LLM Calls: {estimated_stage1_calls} (Stage1) + {estimated_stage2_calls} (Stage2) = {estimated_total}")
        logger.info(f"{'='*80}\n")

        all_results = []

        # Process each rule batch
        for batch_idx, rules_batch in enumerate(tqdm(rule_batches, desc="Rule Batches", unit="batch")):
            logger.info(f"\n{'='*60}")
            logger.info(f"Processing Rule Batch {batch_idx + 1}/{len(rule_batches)} ({len(rules_batch)} rules)")
            logger.info(f"{'='*60}")

            batch_results = []
            stage1_results = []

            for segment in segments:
                logger.info(f"\n  Stage 1: Analyzing {segment['segment_id']} ({segment['char_count']} chars) against {len(rules_batch)} rules")

                result = self.stage1_analyze_segment_batch(segment, rules_batch, language, doc_id)
                if result:
                    stage1_results.append(result)

                import time
                time.sleep(0.5)

            logger.info(f"  Stage 1 Complete: {len(stage1_results)}/{len(segments)} segments processed")

            logger.info(f"\n  Stage 2: Consolidating results for {len(rules_batch)} rules")

            stage2_result = self.stage2_consolidate_batch(rules_batch, stage1_results, language, doc_id)

            if stage2_result:
                batch_results = stage2_result.get('rule_determinations', [])
                all_results.extend(batch_results)
                logger.info(f"  Stage 2 Complete: {len(batch_results)} rules consolidated")

                checkpoint_results = all_results
                if incremental and existing_results:
                    checkpoint_results = self._merge_results(existing_results, all_results, all_rule_ids_ordered)

                self.save_annotation(
                    checkpoint_results,
                    doc_id,
                    language,
                    category,
                    save_mode="checkpoint"
                )
                logger.info(
                    f"  Checkpoint saved after batch {batch_idx + 1}/{len(rule_batches)} "
                    f"({len(checkpoint_results)} rules persisted)"
                )

            import time
            time.sleep(2)

        # Merge with existing results (incremental mode)
        if incremental and existing_results:
            logger.info(f"\nMerging {len(all_results)} new results with {len(existing_results)} existing results")
            all_results = self._merge_results(existing_results, all_results, all_rule_ids_ordered)
            logger.info(f"Merged total: {len(all_results)} results")

        # Print stats
        logger.info(f"\n{'='*80}")
        logger.info(f"LLM Call Statistics")
        logger.info(f"{'='*80}")
        logger.info(f"Stage 1 Calls: {self.stats['stage1_calls']}")
        logger.info(f"Stage 2 Calls: {self.stats['stage2_calls']}")
        logger.info(f"Total Calls: {self.stats['total_calls']}")
        logger.info(f"Rules Processed: {self.stats['rules_processed']}")
        logger.info(f"{'='*80}\n")

        return all_results

    def _merge_results(self, existing_results, new_results, all_rule_ids_ordered):
        """
        Merge new results with existing results at correct positions.

        Args:
            existing_results: List of existing rule results
            new_results: List of new rule results
            all_rule_ids_ordered: Ordered list of all rule IDs

        Returns:
            list: Merged results in correct order
        """
        # Create lookup dictionaries
        existing_dict = {r['rule_id']: r for r in existing_results}
        new_dict = {r['rule_id']: r for r in new_results}

        # Merge in order
        merged = []
        for rule_id in all_rule_ids_ordered:
            if rule_id in new_dict:
                merged.append(new_dict[rule_id])
            elif rule_id in existing_dict:
                merged.append(existing_dict[rule_id])
            else:
                logger.warning(f"Rule {rule_id} not found in existing or new results")

        return merged

    def save_annotation(self, results, doc_id, language, category, save_mode="final"):
        """
        Save annotation results to TWO files:
        1. Main file: Rule compliance results (existing)
        2. Evidence file: Detailed analysis and evidence for each segment (new)
        """
        output_dir = os.path.join(ANNOTATED_DATA_DIR, language, category)
        os.makedirs(output_dir, exist_ok=True)

        # File 1: Main compliance results
        output_file = os.path.join(output_dir, f"{doc_id}_rule_batched_annotation.jsonl")

        # File 2: Detailed evidence file (NEW)
        evidence_file = os.path.join(output_dir, f"{doc_id}_rule_evidence.jsonl")

        # Create summary
        compliant_count = sum(
            1 for r in results if r.get('final_determination', {}).get('compliance_status') == 'compliant')
        non_compliant_count = len(results) - compliant_count

        summary = {
            "document_id": doc_id,
            "language": language,
            "category": category,
            "annotation_type": "rule_batched_two_stage",
            "save_mode": save_mode,
            "total_rules": len(results),
            "compliant_rules": compliant_count,
            "non_compliant_rules": non_compliant_count,
            "overall_compliance_rate": compliant_count / len(results) if results else 0,
            "strict_mode_applied": COMPLIANCE_STRICT_MODE,
            "rules_per_batch": RULES_PER_BATCH,
            "segment_target_size": SEGMENT_TARGET_SIZE,
            "llm_calls_stage1": self.stats['stage1_calls'],
            "llm_calls_stage2": self.stats['stage2_calls'],
            "llm_calls_total": self.stats['total_calls'],
            "annotation_timestamp": results[0].get('annotation_timestamp') if results else ""
        }

        # Save main compliance file
        try:
            self._write_jsonl_atomic(output_file, summary, results)
            logger.info(f"Saved {len(results)} rule compliance results to {output_file} (mode={save_mode})")
        except Exception as e:
            logger.error(f"Failed to save compliance file: {e}")

        # Save detailed evidence file (NEW)
        evidence_records = self._extract_evidence_records(results, doc_id, language, category)

        if evidence_records:
            try:
                evidence_summary = {
                    "document_id": doc_id,
                    "language": language,
                    "category": category,
                    "file_type": "rule_evidence_detailed",
                    "save_mode": save_mode,
                    "total_rules": len(evidence_records),
                    "total_segments_analyzed": sum(len(r.get('segment_analyses', [])) for r in evidence_records),
                    "annotation_timestamp": results[0].get('annotation_timestamp') if results else ""
                }

                self._write_jsonl_atomic(evidence_file, evidence_summary, evidence_records)

                logger.info(f"Saved {len(evidence_records)} rule evidence records to {evidence_file}")
            except Exception as e:
                logger.error(f"Failed to save evidence file: {e}")
        else:
            logger.warning("No evidence records to save")




    def is_already_annotated(self, doc_id, language, category):
        """
        Check if document is already annotated.
        BOTH compliance file AND evidence file must exist.
        """
        output_dir = os.path.join(ANNOTATED_DATA_DIR, language, category)
        compliance_file = os.path.join(output_dir, f"{doc_id}_rule_batched_annotation.jsonl")
        evidence_file = os.path.join(output_dir, f"{doc_id}_rule_evidence.jsonl")

        # Both files must exist
        return os.path.exists(compliance_file) and os.path.exists(evidence_file)

    def check_missing_rules(self, doc_id, language, category, all_rules):
        """
        Check which rules are missing from existing annotation.
        Check BOTH compliance and evidence files.
        """
        output_dir = os.path.join(ANNOTATED_DATA_DIR, language, category)
        compliance_file = os.path.join(output_dir, f"{doc_id}_rule_batched_annotation.jsonl")
        evidence_file = os.path.join(output_dir, f"{doc_id}_rule_evidence.jsonl")

        if not os.path.exists(compliance_file) or not os.path.exists(evidence_file):
            # No existing files, all rules are missing
            return None, all_rules, [r['rule_id'] for r in all_rules]

        existing_rule_ids = set()
        existing_results = []

        try:
            with open(compliance_file, 'r', encoding='utf-8') as f:
                f.readline()  # Skip summary
                for line in f:
                    if line.strip():
                        result = json.loads(line)
                        rule_id = result.get('rule_id')
                        if rule_id:
                            existing_results.append(result)
                            existing_rule_ids.add(rule_id)
        except Exception as e:
            logger.error(f"Failed to load existing compliance file: {e}")
            return None, all_rules, [r['rule_id'] for r in all_rules]

        # Find missing rules
        missing_rules = []
        all_rule_ids_ordered = []

        for rule in all_rules:
            rule_id = rule['rule_id']
            all_rule_ids_ordered.append(rule_id)
            if rule_id not in existing_rule_ids:
                missing_rules.append(rule)

        logger.info(
            f"Rule check: {len(all_rules)} total, {len(existing_rule_ids)} existing, {len(missing_rules)} missing")

        if missing_rules:
            logger.info(f"Missing rule IDs: {[r['rule_id'] for r in missing_rules]}")

        return existing_results, missing_rules, all_rule_ids_ordered

    def reset_stats(self):
        """Reset call statistics."""
        self.stats = {
            'stage1_calls': 0,
            'stage2_calls': 0,
            'total_calls': 0,
            'rules_processed': 0
        }

    def generate_evidence_file_from_cache(self, doc_id, language, category):
        """
        Generate evidence file from cache without calling LLM.
        Called when compliance file is complete but evidence file is missing/incomplete.

        Returns:
            bool: True if successful, False otherwise
        """
        logger.info(f"Generating evidence file from cache for {doc_id}...")

        output_dir = os.path.join(ANNOTATED_DATA_DIR, language, category)
        compliance_file = os.path.join(output_dir, f"{doc_id}_rule_batched_annotation.jsonl")
        evidence_file = os.path.join(output_dir, f"{doc_id}_rule_evidence.jsonl")

        # Load compliance results
        compliance_results = []
        try:
            with open(compliance_file, 'r', encoding='utf-8') as f:
                f.readline()  # Skip summary
                for line in f:
                    if line.strip():
                        compliance_results.append(json.loads(line))
        except Exception as e:
            logger.error(f"Failed to load compliance file: {e}")
            return False

        logger.info(f"Loaded {len(compliance_results)} compliance results")

        # Extract evidence records from cache
        evidence_records = self._extract_evidence_records(compliance_results, doc_id, language, category)

        if not evidence_records:
            logger.warning("No evidence records found in cache")
            return False

        logger.info(f"Extracted {len(evidence_records)} evidence records from cache")

        # Save evidence file
        try:
            evidence_summary = {
                "document_id": doc_id,
                "language": language,
                "category": category,
                "file_type": "rule_evidence_detailed",
                "total_rules": len(evidence_records),
                "total_segments_analyzed": sum(len(r.get('segment_analyses', [])) for r in evidence_records),
                "generated_from_cache": True,
                "annotation_timestamp": compliance_results[0].get('annotation_timestamp') if compliance_results else ""
            }

            self._write_jsonl_atomic(evidence_file, evidence_summary, evidence_records)

            logger.info(f"✅ Generated evidence file with {len(evidence_records)} records from cache: {evidence_file}")
            return True

        except Exception as e:
            logger.error(f"Failed to save evidence file: {e}")
            return False

    def _extract_evidence_records(self, compliance_results, doc_id, language, category):
        """
        Extract detailed evidence records from compliance results and cache.

        Returns:
            list: List of evidence record dictionaries
        """
        evidence_records = []

        for result in compliance_results:
            rule_id = result.get('rule_id')
            if not rule_id:
                continue

            # Get segment analyses from cache
            segment_analyses = self._get_segment_analyses_from_cache(doc_id, rule_id)

            # Build evidence record
            evidence_record = {
                "rule_id": rule_id,
                "rule_content": result.get('rule_content', '')[:500],
                "compliance_status": result.get('final_determination', {}).get('compliance_status', 'unknown'),
                "determination_reason": result.get('final_determination', {}).get('reason', ''),
                "segment_analyses": segment_analyses,
                "segment_count": len(segment_analyses),
                "document_id": doc_id,
                "language": language,
                "category": category
            }

            evidence_records.append(evidence_record)

        return evidence_records

    def _get_segment_analyses_from_cache(self, doc_id, rule_id):
        """
        Get segment-level analysis and evidence from cache.

        Returns:
            list: List of segment analysis dictionaries
        """
        segment_analyses = []

        # Load cache
        cache = self._load_cache()

        # Find all cache entries for this document
        for cache_key, cache_data in cache.items():
            if not cache_key.startswith(f"{doc_id}_stage1_"):
                continue

            # Extract segment_id from cache key
            # Format: {doc_id}_stage1_{segment_id}_{rule_ids}
            parts = cache_key.split('_')
            if len(parts) < 4:
                continue

            segment_id = parts[3]

            # Find analysis for this rule_id in the batch result
            rule_analyses = cache_data.get('rule_analyses', [])

            for analysis in rule_analyses:
                if analysis.get('rule_id') == rule_id:
                    segment_analyses.append({
                        "segment_id": segment_id,
                        "segment_location": cache_data.get('segment_location', ''),
                        "segment_char_count": cache_data.get('segment_char_count', 0),
                        "is_relevant": analysis.get('is_relevant', False),
                        "relevance_score": analysis.get('relevance_score', 0.0),
                        "individual_compliance": analysis.get('individual_compliance', 'unknown'),
                        "evidence": analysis.get('evidence', ''),
                        "analysis": analysis.get('analysis', ''),
                        "confidence": analysis.get('confidence', 'unknown')
                    })
                    break

        # Sort by segment_id
        segment_analyses.sort(key=lambda x: x['segment_id'])

        return segment_analyses
