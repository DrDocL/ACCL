"""Deterministic offline checks. No weights, network, corpus, or credentials required."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from accl.methods.delp import DeLPAdapter
from accl.methods.qwen import QwenPlusAdapter
from accl.methods.neural_conflict import NeuralConflictAdapter
from accl.methods.rule_metrics import paired
from accl.methods.span_distance import distances
from accl.methods.structural_views import structural_view
from run_reviewed_cases import run_case


class Checks(unittest.TestCase):
    def setUp(self):
        self.rules = [dict(id=str(i), desc=d, version="1", violation=i==1, eligible=i<2)
                      for i,d in enumerate(("alpha", "missing", "skip"))]
        self.case = dict(document_text="alpha beta", rules=self.rules,
                         trace_artifacts={"section_structure":[
                             dict(node_id="A", char_start=0, char_end=6, heading_end=3),
                             dict(node_id="B", char_start=6, char_end=10)],
                             "links":[dict(source="B",target="A",type="parent")]})

    def test_structure(self):
        adapter = DeLPAdapter()
        scores = [adapter.evaluate_structural(dict(self.case, rho_T=t)).metrics for t in (0, .6, 1)]
        self.assertTrue(all(s["F1"]==1 and s["valid_rules"]==2 for s in scores))
        self.assertIsNone(adapter.evaluate_structural(dict(self.case, rules=[])).metrics["F1"])

    def test_inputs(self):
        mask = dict(id=1, retained_edge_indices=[])
        x = structural_view(self.case, mask, "edges_only")
        self.assertEqual(x["document_text"],self.case["document_text"])
        mask["removed_headings"]=["A"]
        with self.assertRaises(ValueError):
            structural_view(self.case, mask, "edges_only")
        self.assertEqual(structural_view(self.case,mask,"fragmentation")["document_text"], "ha beta")

    def test_ablation(self):
        view = lambda s:dict(document_text=s)
        full, reduced = view("alpha"),view("gamma")
        d = DeLPAdapter()
        summary = d.evaluate_ablation(dict(target_rule_set=self.rules,full_input=full,ablated_input=reduced))
        self.assertEqual(summary.metrics["full_vs_ablated_delta"], .5)
        joined = run_case(dict(self.case, views={"Full":full,"L+H":full,"L+R":reduced,"L":reduced}),
                          d, None, "ablation")
        self.assertEqual(joined["common"]["L"]["accuracy"],.5)

    def test_invalid(self):
        class Fake:
            def generate(self, messages, model_name):
                return "non_compliant" if "missing" in messages[-1]["content"] else "?"
        rows=QwenPlusAdapter(backend=Fake()).evaluate_structural(self.case).details["decision_trace"]["rows"]
        other=DeLPAdapter().evaluate_structural(self.case).details["decision_trace"]["rows"]
        self.assertEqual(paired(dict(a=rows,b=other))["b"]["valid_rules"],1)

    def test_neural(self):
        with patch.object(NeuralConflictAdapter,"_classify_nodes",return_value=(False,.1,[])):
            r=NeuralConflictAdapter().evaluate_structural(self.case)
            self.assertAlmostEqual(r.metrics["F1"],2/3)

    def test_gap(self):
        case=dict(span=6)
        self.assertEqual(distances(case,"aaa\nNode B: zzz",["aaa","zzz"])["packed_char_gap"],9)
        self.assertIsNone(distances(case,"aaa",["aaa","zzz"])["packed_char_gap"])
        self.assertIsNone(distances(case,"",[],separate=True)["packed_char_gap"])


if __name__=="__main__":
    unittest.main()
