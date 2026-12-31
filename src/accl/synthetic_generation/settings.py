"""Synthetic generation settings (environment-based).

Adapted from CLIMB processing pipeline for standalone use in ACCL code release.
"""
import os

# Base directories (overridable via environment)
BASE_DIR = os.getenv("ACCL_SYNTH_BASE_DIR", os.getcwd())
RAW_DATA_DIR = os.path.join(BASE_DIR, "raw_data")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "processed_data")
PROCESSED_RULE_DIR = os.path.join(BASE_DIR, "processed_rule")
ANNOTATED_DATA_DIR = os.path.join(BASE_DIR, "annotated_data")
GENERATED_DOC_DIR = os.path.join(BASE_DIR, "generated_doc")
GENERATED_DATA_DIR = os.path.join(BASE_DIR, "generated_data")

# Languages and categories
LANGUAGES = ["Chinese", "English"]
CATEGORIES = ["Annual", "Building", "Legal", "Technical"]

# LLM configuration
_root = os.getenv("LLM_API_BASE_URL", "").rstrip("/")
LLM_API_BASE_URL = (_root + "/chat/completions" if _root and not _root.endswith("/chat/completions")
                    else _root or os.getenv("LLM_API_BASE", ""))
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MAX_TOKENS = 8000
LLM_TEMPERATURE = 0.3
LLM_TIMEOUT = 120
LLM_RETRY_TIMES = 3

LLM_MODELS = {
    "Chinese": os.getenv("LLM_MODEL_CHINESE", "glm-5"),
    "English": os.getenv("LLM_MODEL_ENGLISH", "gpt-4o"),
}

REWRITE_MODELS = {
    "Chinese": os.getenv("REWRITE_MODEL_CHINESE", "glm-5"),
    "English": os.getenv("REWRITE_MODEL_ENGLISH", "gpt-4o"),
}

# Annotation configuration
MAX_TOKENS_PER_REQUEST = 100000
SAFETY_MARGIN = 0.8
MIN_SEGMENT_LENGTH = 50
COMPLIANCE_STRICT_MODE = True
SEGMENT_TARGET_SIZE = 80000
LLM_JSON_RETRY_MAX = 3
MIN_SEGMENTS_PER_DOC = 1
MAX_SEGMENTS_PER_DOC = 15
RULES_PER_BATCH = 8
MAX_RULE_CHARS_PER_RULE = 500
MAX_BATCH_PROMPT_CHARS = 100000
COMPLIANCE_LABELS = ["compliant", "non_compliant"]

# Preprocessing configuration
MAX_WORKERS = 2
BATCH_SIZE = 10
SUPPORTED_EXTENSIONS = [".pdf", ".json", ".jsonl"]
