"""Offline regression tests for the revision protocol. No corpus or hosted calls."""
import unittest
from hashlib import sha256
from unittest.mock import Mock, patch

from accl.revision import EXTRA, allocation, evidence_pair, inventory, verifier_pair
from accl.reporting import summarize
from accl.methods.delp import DeLPAdapter
from accl.methods.qwen import QwenPlusAdapter, DeterministicQwenBackend
from accl.methods.llm_backend import LLMBackend
from accl.methods.rag_compliance import RAGComplianceAdapter
from accl.methods.neural_conflict import NeuralConflictAdapter
from accl.methods.structural_views import displaced, topology_view
from accl.methods.token_budget import fit, chunks
from accl.methods.wording import summary
from accl.experiments.variant import VariantExperiment
from accl.experiments.scalability import ScalabilityExperiment
from accl.error_analysis.aggregate import standardized_slots
from accl.error_analysis.taxonomy import PAPER_ERROR_TAXONOMY
from run_reviewed_cases import run_case


class Checks(unittest.TestCase):
    def setUp(self):
        self.rule = dict(id="r", version="v", eligible=True, violation=False, desc="shall deliver")
        self.word = dict(document_id="d", group_id="g", rule_id="r", background_type="English/Legal",
                         variants=list("abcd"), ground_truth=dict.fromkeys("abcd", True),
                         trace_artifacts={"fixed_evidence":"deliver", "template_ids":["x","x","x","y"]})

    def votes(self, replies):
        adapter = RAGComplianceAdapter()
        with patch.object(adapter, "_llm_verify", side_effect=replies) as call:
            row = VariantExperiment(None).evaluate_case(adapter,self.word)
            self.assertEqual({c.args[1] for c in call.call_args_list},{"deliver"})
            return row

    def test_unanimous_wrong(self):
        row = self.votes(["NON-COMPLIANT"]*4)
        self.assertEqual((row["accuracy"],row["kappa_C"],summary([row])["sigma_P"]),(0,1,0))
        self.assertEqual(self.votes(["COMPLIANT"]*4)["accuracy"],1)

    def test_invalid_and_tie(self):
        row = self.votes(["COMPLIANT","NON_COMPLIANT","?",""])
        s = summary([row])
        self.assertEqual((row["valid_votes"],row["invalid_votes"],s["majority"],s["sigma_P"]),(2,2,.5,.5))
        self.assertEqual(summary([self.votes(["?"]*4)])["groups"],0)
        other = dict(self.votes(["COMPLIANT"]*4),document_id="other")
        self.assertEqual(summary([row,other])["sigma_P"],.25)

    def test_polarity(self):
        self.word["ground_truth"]["a"] = False
        with self.assertRaises(ValueError):
            DeLPAdapter().evaluate_variant(self.word)

    def test_adapters(self):
        self.assertAlmostEqual(DeLPAdapter().evaluate_variant(self.word).metrics["nu_R"],1/3)
        q = QwenPlusAdapter(DeterministicQwenBackend())
        self.assertTrue(q.is_mock)
        self.assertEqual(q.evaluate_variant(self.word).real_status,"not_real")
        n = NeuralConflictAdapter()
        with patch.object(n,"_embed",return_value=[1.,0.]), patch.object(n,"_classify_nodes",return_value=(True,)) as f:
            self.assertEqual(n.evaluate_variant(self.word).metrics["sigma_R"],0)
            self.assertEqual(f.call_count,4)

    def test_span(self):
        trace = dict(chapters={"a":dict(sequence="I",index=1),"b":dict(sequence="I",index=11)},
                     evidence_texts={"a":"abc","b":"xyz"})
        case = dict(trace_artifacts=trace,cell="Chinese/Annual",pair_id="p",evidence_nodes=["a","b"])
        self.assertEqual(evidence_pair(case)["span"],9)
        out = run_case(dict(case, rules=[self.rule], document_id="d", repeat=0, instance_id=1),
                       DeLPAdapter(),None,"span")
        self.assertIn(out["binary_correct"],(0,1))
        trace["chapters"]["b"]["sequence"]="II"
        with self.assertRaises(ValueError):
            evidence_pair(case)

    def test_nested(self):
        rows = [dict(document_id=d,cell="English/Annual",source="real",task="span",method="Qwen-Plus",
                     pair_id="pair",instance_id=i,repeat=r,results=dict(span=1,rule_id="r",true_label=True,
                     binary_correct=int(d=="a"))) for d in "ab" for i in range(32) for r in range(3)]
        out = summarize(rows)
        window = next(v for v in out["spans"] if v["group"]=="window")
        self.assertEqual((window["mean"], window["documents"]),(.5,2))
        self.assertAlmostEqual(window["sd"],.5**.5)
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        with self.assertRaises(ValueError):
            summarize(rows+rows[:1])

    def test_tokens(self):
        tok = Mock(name_or_path="local")
        tok.return_value = dict(offset_mapping=[(i,i+1) for i in range(520)])
        self.assertEqual(list(map(len,chunks("x"*520,tok))),[512,72])
        tok.apply_chat_template.side_effect=lambda msg,**kw: list(msg)
        text,log = fit(["ab","cd","ef"],lambda x:x,tok,4)
        self.assertEqual((text,log["retained_indices"]),("abef",[0,2]))

    def test_wrapped_token_ids(self):
        from accl.methods.token_budget import prompt_length
        tok = Mock()
        tok.apply_chat_template.return_value = {"input_ids":list(range(10)), "attention_mask":[1]*10}
        self.assertEqual(prompt_length(tok,[]),10)
        tok.encode.return_value = [1,2]
        cfg = dict(local_tokenizer="test",evidence_limit=3,prompt_limit=9)
        with patch("accl.methods.token_budget.tokenizer",return_value=tok):
            adapter = RAGComplianceAdapter()
            with patch.object(adapter._verifier,"generate") as call:
                reply,log = adapter._verify_packets("rule","text",cfg)
                self.assertEqual((reply,log["status"],log["prompt_tokens"]),("","over_budget",10))
                call.assert_not_called()

    def test_provider(self):
        client = LLMBackend(api_key="unit")
        client._api_base = "unused"
        with patch.object(client._session,"post") as post:
            post.return_value.json.return_value = dict(model="returned",choices=[dict(message=dict(content="ok"))])
            client.generate([],attempts=1)
            self.assertIs(post.call_args.kwargs["json"]["enable_thinking"],False)
            self.assertEqual(client.returned_model,"returned")

    def test_frozen(self):
        packet = dict(selected=["a","b"], evidence="same", sha256=sha256(b"same").hexdigest())
        backends = {k:Mock(returned_model=k) for k in ("Qwen","Gemini")}
        for b in backends.values():
            b.generate.return_value="COMPLIANT"
        case = dict(rules=[self.rule],frozen_packets={"r":packet})
        verifier_pair(case,backends)
        self.assertEqual(backends["Qwen"].generate.call_args, backends["Gemini"].generate.call_args)
        packet["evidence"]="changed"
        with self.assertRaises(ValueError):
            verifier_pair(case,backends)

    def test_slots(self):
        counts = dict.fromkeys(PAPER_ERROR_TAXONOMY["RAG-Compliance"],1)
        counts["retrieval_missing"]=2
        slots = standardized_slots("RAG-Compliance","Annual",counts)
        self.assertEqual(slots,{"E12":25,"E13":13,"E14":12})

    def test_manifest(self):
        rows = []
        def add(n,c,part,cell):
            for i in range(n):
                rows.append(dict(document_id=str(len(rows)),cohort=c,split=part,cell=cell))
        for cell,n in EXTRA.items():
            add(n,"additional","test",cell)
            add(15-n,"core","test",cell)
            add(15,"synthetic","test",cell)
        for c,m in (("core",1),("synthetic",4)):
            add(140*m,c,"train",cell)
            add(30*m,c,"val",cell)
        self.assertEqual(len(allocation(rows)),1090)
        with self.assertRaises(ValueError):
            allocation(rows+rows[:1])

    def test_catalog(self):
        rows = [dict(rule_id=str(i),cell="English/Building" if i<32 else "English/Annual",
                     sha256="a"*64,background=str(int(i in [0,1,2,3,4,5,7,8] or 32<=i<67)),
                     register_id="r"+str(i)) for i in range(408)]
        registry,allowed = inventory(rows)
        self.assertEqual((len(registry),len(allowed)),(408,349))
        self.assertTrue("6" in allowed and "11" not in allowed)
        with self.assertRaises(ValueError):
            inventory(rows[:-1])

    def test_metadata(self):
        case = dict(document_text="AB", section_order=[1,0], trace_artifacts=dict(
            retained_links=[],section_structure=[dict(node_id=n,char_start=i,char_end=i+1)
                                                for i,n in enumerate("xy")]))
        changed = topology_view(displaced(case,"Qwen-Plus"),"Topo-Qwen")
        self.assertIn("Section y",changed["prompt_sections"][0])
        self.assertTrue(changed["prompt_sections"][0].endswith("A\n"))
        with self.assertRaises(ValueError):
            displaced(dict(case, section_order=[1,1]),"Qwen-Plus")

    def test_retrieval_miss(self):
        adapter = RAGComplianceAdapter()
        trace = dict(retrieval_candidates={k:k for k in "abcdef"}, evidence_texts={"a":"a","f":"f"})
        case = dict(rule_id="r", rule_text="test", evidence_nodes=["a","f"], true_label=True,
                    span=3, trace_artifacts=trace)
        with patch.object(adapter,"_score_packets",return_value=[6,5,4,3,2,1]), \
                patch.object(adapter,"_llm_verify",return_value="NON-COMPLIANT"), \
                patch("accl.methods.rag_compliance._get_scorer",return_value=None):
            row = adapter.evaluate_multihop(case)
            self.assertEqual(row.metrics["eps_ret"],1.)
            self.assertIsNone(row.metrics["eps_rea"])

    def test_structural_summary(self):
        rows = []
        for c in EXTRA:
            for i in range(32):
                for step in range(6):
                    scores = dict(Base={"F1":.1*step}, Topo={"F1":.1*step+.1}, Displaced={"F1":.1*step})
                    results = dict(mode="edges_only",rho_T=step/5,mask_id=step,input_sha256="text",common=scores)
                    rows.append(dict(cell=c,document_id=c,source="real",task="structure",method="DeLP",
                                     instance_id=i,repeat=0,results=results))
        report = summarize(rows)
        loss = next(r for r in report["conditions"] if r["metric"]=="Base intact-masked")
        self.assertAlmostEqual(loss["macro"],.5)
        self.assertAlmostEqual(report["six_level_gains"][0]["points"],10.)

    def test_timing(self):
        exp = ScalabilityExperiment(None)
        cases = exp.build_cases()
        for pages, item in zip(exp.page_sizes,cases,strict=True):
            self.assertEqual(len(item["document_text"]),pages*3000)
            sections = item["trace_artifacts"]["section_structure"]
            self.assertEqual(sections[-1]["char_end"],pages*3000)
            self.assertTrue(all(a["char_end"]==b["char_start"] for a,b in zip(sections,sections[1:])))
        case = cases[0]
        row = exp.evaluate_case(DeLPAdapter(),case)
        self.assertEqual((row["queries"],row["document_chars"]),(2,150000))
        with self.assertRaises(ValueError):
            exp.evaluate_case(QwenPlusAdapter(DeterministicQwenBackend()),case)
        a = NeuralConflictAdapter()
        with patch.object(a,"_embed",return_value=[1.,0.]),patch.object(a,"_classify_nodes") as call:
            self.assertGreater(exp.evaluate_case(a,case)["embedding_vectors"],1)
            self.assertEqual(call.call_count,2)


if __name__ == "__main__":
    unittest.main()
