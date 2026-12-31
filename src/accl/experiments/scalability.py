"""Scalability experiment — measures input size, inference time, and preprocessing time
across document sizes (50, 100, 150, 200 page equivalents) for all four method families."""

import time

from .base import ExperimentBase


class ScalabilityExperiment(ExperimentBase):
    experiment_type = "scalability"
    page_sizes = [50, 100, 150, 200]
    chars_per_page = 3000

    def _generate_synthetic_doc(self, pages: int) -> dict:
        """Generate a synthetic document at a given page-count equivalent."""
        total_chars = pages * self.chars_per_page
        # Build section-structured content at target length
        single_section = (
            "Section {id}. This section describes compliance obligations and requirements. "
            "The party shall comply with all applicable regulations. "
            "Cross-references to Section {prev} and Section {next} are maintained. "
            "All obligations under this section must be fulfilled in accordance with standard practice."
        )
        text_parts = []
        edges = []
        total_len = 0
        while total_len < total_chars:
            i = len(text_parts)
            sec_id = str(i + 1)
            content = single_section.format(id=sec_id, prev=max(0, i), next=i+2)
            text_parts.append(content)
            total_len += len(content) + (2 if i else 0)
            if i:
                edges.append([str(i), sec_id])
        document_text = "\n\n".join(text_parts)[:total_chars]
        sections, pos = [], 0
        for i, part in enumerate(text_parts):
            if pos >= len(document_text):
                break
            end = min(pos+len(part)+2, len(document_text))
            sections.append(dict(node_id=str(i+1), title=f"Section {i+1}", depth=1,
                                 char_start=pos, char_end=end))
            pos = end
        edges = edges[:len(sections)-1]
        return {
            "document_id": f"synthetic_{pages}p",
            "background_type": "synthetic",
            "document_text": document_text,
            "rules": [
                {"id": "sr_1", "type": "structure", "desc": "Maintain hierarchy across sections."},
                {"id": "sr_2", "type": "structure", "desc": "All sections must reference their parent."},
            ],
            "degradation_level": 0.0,
            "rho_T": 1.0,
            "trace_artifacts": {
                "original_edges": edges,
                "retained_edges": edges,
                "page_count": pages,
                "section_structure": sections,
            },
        }

    def build_cases(self) -> list[dict]:
        return [self._generate_synthetic_doc(p) for p in self.page_sizes]

    def evaluate_case(self, adapter, case):
        """Measure the two phases directly on an unlabelled workload."""
        from accl.methods.rag_compliance import _score_chunk
        if adapter.is_mock:
            raise ValueError("Test backends cannot supply timing results")
        name = adapter.canonical_name
        sections = case["trace_artifacts"]["section_structure"]
        text = case["document_text"]
        rules = case["rules"]
        if not sections or not rules or any(not r["desc"].strip() for r in rules):
            raise ValueError("Empty timing workload")
        pos = 0
        pieces = {}
        for s in sections:
            end = s["char_end"]
            if s["char_start"] != pos or not pos < end <= len(text) or s["node_id"] in pieces:
                raise ValueError("Invalid timing section")
            pieces[s["node_id"]] = text[pos:end]
            pos = end
        if pos != len(text):
            raise ValueError("Incomplete section coverage")
        calls = 0
        start = time.perf_counter()
        if name == "DeLP":
            facts = adapter._extract_facts(text)
            queries = adapter._build_symbolic_rules(rules)
            if len(queries) != len(rules) or any(not q.body for q in queries):
                raise ValueError("Missing symbolic queries")
            engine = adapter._build_engine(facts, queries)
            size = dict(facts=len(facts))
        elif name == "NeuralConflict":
            encoded = {n: adapter._embed(t) for n, t in pieces.items()}
            size = dict(embedding_vectors=len(encoded))
        elif name == "Qwen-Plus":
            prompts = [adapter.prepare(case, r["desc"], list(pieces.values())) for r in rules]
            size = dict(input_tokens=[log["prompt_tokens"] for _,log in prompts])
        elif name == "RAG-Compliance":
            chunks = adapter._chunk_document(text)
            if not chunks:
                raise ValueError("No indexed chunks")
            index = adapter._embed(chunks)
            size = dict(indexed_chunks=len(chunks))
        else:
            raise ValueError("Unsupported timing method")
        ready = time.perf_counter()
        for i, r in enumerate(rules):
            if name == "DeLP":
                engine.warranted(queries[i].head)
            elif name == "NeuralConflict":
                adapter._classify_nodes(r["desc"], list(pieces), pieces, encoded=encoded)
            elif name == "Qwen-Plus":
                adapter.backend.generate(prompts[i][0], adapter.model_name)
                calls += 1
            else:
                query = adapter._embed([r["desc"]])[0]
                rank = sorted(range(len(chunks)), key=lambda j: _score_chunk(index[j], query)[0],
                              reverse=True)
                adapter._llm_verify(r["desc"], "\n\n".join(chunks[j] for j in rank[:5]), frozen=True)
                calls += 1
        end = time.perf_counter()
        if name in ("Qwen-Plus","RAG-Compliance") and calls != len(rules):
            raise ValueError("Incomplete hosted timing run")
        try:
            import resource
            size["process_peak_rss_native"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        except ImportError:
            size["process_peak_rss_native"] = None
        return dict(experiment_type=self.experiment_type, method=name, document_id=case["document_id"],
                    page_count=case["trace_artifacts"]["page_count"], document_chars=len(text),
                    workload="synthetic_timing", queries=len(rules), calls=calls,
                    preprocess_time_sec=ready-start, inference_time_sec=end-ready, **size)

    def execute(self) -> list[dict]:
        rows = []
        for case in self.build_cases():
            for method_name in self.run.method_names:
                from accl.methods.registry import get_method_spec
                spec = get_method_spec(method_name)
                adapter = spec.adapter_cls()
                rows.append(self.evaluate_case(adapter, case))
        return rows
