from types import MappingProxyType


PAPER_ERROR_TAXONOMY = MappingProxyType(
    {
        "DeLP": ("kb_construction_failure", "rule_mapping_failure", "inference_chain_break", "timeout_explosion"),
        "NeuralConflict": ("semantic_drift", "similarity_threshold_error", "context_loss"),
        "Qwen-Plus": ("hallucination", "evidence_omission", "reasoning_error", "instruction_misinterpretation"),
        "RAG-Compliance": ("retrieval_missing", "retrieval_noise", "verifier_decision_error"),
        "Gemini-2.5-Pro": ("hallucination", "evidence_omission", "reasoning_error", "instruction_misinterpretation"),
    }
)
