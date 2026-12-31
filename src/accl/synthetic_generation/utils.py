import os
import logging
import json
from accl.synthetic_generation.settings import LOG_FILE, PROCESSED_DATA_DIR, LANGUAGES, CATEGORIES, DOC_TYPES


def setup_logging():
    """
    Configure logging to file and console.
    """
    logger = logging.getLogger("CLIMB_Processor")
    logger.setLevel(logging.INFO)

    # File handler for errors and info
    fh = logging.FileHandler(LOG_FILE, encoding='utf-8')
    fh.setLevel(logging.INFO)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def ensure_directories():
    """
    Create the processed_data directory structure matching raw_data.
    """
    for lang in LANGUAGES:
        for cat in CATEGORIES:
            for dtype in DOC_TYPES:
                path = os.path.join(PROCESSED_DATA_DIR, lang, cat, dtype)
                os.makedirs(path, exist_ok=True)


def get_all_files(base_dir):
    """
    Recursively find all supported files in raw_data.
    Returns a list of tuples: (file_path, lang, category, doc_type)
    """
    file_list = []
    for lang in LANGUAGES:
        for cat in CATEGORIES:
            for dtype in DOC_TYPES:
                search_dir = os.path.join(base_dir, lang, cat, dtype)
                if not os.path.exists(search_dir):
                    continue

                for root, _, files in os.walk(search_dir):
                    for file in files:
                        if any(file.endswith(ext) for ext in [".pdf", ".json", ".jsonl"]):
                            full_path = os.path.join(root, file)
                            file_list.append((full_path, lang, cat, dtype))
    return file_list


def save_jsonl(data_list, output_path):
    """
    Save list of dictionaries to a JSONL file with UTF-8 encoding.
    ensure_ascii=False prevents unicode escape sequences.
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in data_list:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
