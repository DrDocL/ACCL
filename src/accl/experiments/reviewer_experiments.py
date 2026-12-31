"""Symbolic sensitivity experiment: S1 (baseline DeLP), S2 (hierarchy), S3 (ontology) comparison."""
from pathlib import Path
from accl.experiments.base import ExperimentRun
from accl.experiments.structural import StructuralExperiment
from accl.experiments.multihop import MultihopExperiment


class SymbolicSensitivityExperiment(StructuralExperiment):
    """Compare symbolic configurations; S2 does not isolate a hierarchy-only effect."""
    experiment_type = "symbolic_sensitivity"

    def __init__(self, run: ExperimentRun):
        super().__init__(run)
        self._sensitivity_methods = ["DeLP", "DeLP-Hierarchy", "DeLP-Ontology"]

    def execute(self) -> list[dict]:
        import sys, time
        rows: list[dict] = []
        capability_name = "structural"
        cases = self.build_cases()
        n_cases = len(cases)
        n_methods = len(self._sensitivity_methods)
        for ci, case in enumerate(cases):
            for mi, method_name in enumerate(self._sensitivity_methods):
                eval_idx = ci * n_methods + mi + 1
                t0 = time.time()
                from accl.methods.registry import get_method_spec
                spec = get_method_spec(method_name)
                if capability_name not in spec.capabilities:
                    raise ValueError(f"Method '{method_name}' does not support '{capability_name}'")
                adapter = spec.adapter_cls()
                rows.append(self.evaluate_case(adapter, case))
                sys.stderr.write(
                    f"\r  [{eval_idx}/{n_cases * n_methods}] {case.get('document_id','?')} rho={case.get('degradation_level','?'):.1f} {method_name} ({time.time()-t0:.1f}s)   "
                )
                sys.stderr.flush()
        sys.stderr.write("\n")
        return rows


class TopologyMitigationExperiment(StructuralExperiment):
    """Compare baseline vs topology-aware variants for all 4 method families."""
    experiment_type = "topology_mitigation"

    def __init__(self, run: ExperimentRun):
        super().__init__(run)
        pairs = [
            ("DeLP", "Topo-DeLP"),
            ("NeuralConflict", "Topo-Neural"),
            ("Qwen-Plus", "Topo-Qwen"),
            ("RAG-Compliance", "Topo-RAG"),
        ]
        if run.params.get("offline_only"):
            pairs = [(b, t) for b, t in pairs if b in ("DeLP", "NeuralConflict")]
        self._pairs = pairs

    def execute(self) -> list[dict]:
        import gzip, json, sys, time
        rows: list[dict] = []
        capability_name = "structural"
        cases = self.build_cases()
        n_cases = len(cases)
        n_pairs = len(self._pairs)
        total_evals = n_cases * n_pairs * 2  # each pair evaluates 2 adapters

        # --- checkpoint: load completed case keys ---
                # Use stable checkpoint key: language + category so resume works across restarts
        lang = self.run.params.get("language", "??")
        cat = self.run.params.get("category", "??")
        # Never resume a run built with the retired header-query proxy.
        ckpt_path = self.run.output_dir / f".ckpt_topo_typed_v1_{lang}_{cat}.json.gz"
        completed_keys: set[tuple] = set()
        if ckpt_path.exists():
            try:
                saved = json.loads(gzip.decompress(ckpt_path.read_bytes()).decode("utf-8"))
                rows = saved
                for r in saved:
                    completed_keys.add((r.get("document_id"), r.get("degradation_level")))
                print(f"  [checkpoint] loaded {len(rows)} rows, {len(completed_keys)} cases already done", flush=True)
            except Exception:
                print(f"  [checkpoint] corrupt, starting fresh", flush=True)
                rows = []
                completed_keys = set()

        def _save_ckpt():
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            ckpt_path.write_bytes(gzip.compress(json.dumps(rows, ensure_ascii=False).encode("utf-8")))

        for ci, case in enumerate(cases):
            case_key = (case.get("document_id"), case.get("degradation_level"))
            if case_key in completed_keys:
                continue  # already done in previous run

            doc_id = case_key[0]
            level = case_key[1]
            pi = 0
            case_rows = []
            for baseline_name, topo_name in self._pairs:
                pi += 1
                eval_idx = len(completed_keys) * n_pairs + ci * n_pairs + pi
                t0 = time.time()
                from accl.methods.registry import get_method_spec
                base_spec = get_method_spec(baseline_name)
                topo_spec = get_method_spec(topo_name)
                if capability_name not in base_spec.capabilities or capability_name not in topo_spec.capabilities:
                    continue
                base_adapter = base_spec.adapter_cls()
                topo_adapter = topo_spec.adapter_cls()
                base_row = self.evaluate_case(base_adapter, case)
                topo_row = self.evaluate_case(topo_adapter, case)
                base_row["comparison"] = "baseline"
                topo_row["comparison"] = "topology_aware"
                case_rows.append(base_row)
                case_rows.append(topo_row)
                elapsed = time.time() - t0
                sys.stderr.write(
                    f"\r  [{eval_idx}/{total_evals}] {doc_id} rho={level:.1f} {baseline_name}/{topo_name} ({elapsed:.1f}s)   "
                )
                sys.stderr.flush()
            rows.extend(case_rows)
            _save_ckpt()  # checkpoint after each case

        sys.stderr.write("\n")
        # Clean up checkpoint on successful completion
        # Only clean up on full success
        if ckpt_path.exists():
            ckpt_path.unlink()
            print(f"  [checkpoint] removed {ckpt_path.name}", flush=True)
        return rows


class LLMSensitivityExperiment(MultihopExperiment):
    """Table S3 is restricted to hash-checked, frozen RAG inputs."""
    experiment_type = "llm_sensitivity"

    def execute(self):
        from accl.methods.rag_compliance import RAGComplianceAdapter
        from accl.methods.gemini import GeminiAdapter
        from accl.methods.rule_metrics import validate_catalog
        from accl.revision import verifier_pair, load_inventory
        if not self.run.params.get("allow_hosted"):
            raise ValueError("For hosted calls use scripts/run_reviewed_cases.py --task verifier --method RAG-Compliance --allow-hosted")
        catalog, allowed = load_inventory(Path(self.run.params["catalog"]))
        backends = {"Qwen": RAGComplianceAdapter()._verifier, "Gemini": GeminiAdapter()._backend}
        rows = []
        for case in self.build_cases():
            validate_catalog(case, catalog, allowed)
            data = {k:case[k] for k in ("document_id","cell","source","instance_id","repeat","pair_id","span")}
            rows.append(dict(data, results=verifier_pair(case, backends)))
        return rows
