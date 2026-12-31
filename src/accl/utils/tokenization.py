import re

try:
    import jieba  # type: ignore
except (ImportError, MemoryError):
    jieba = None

CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]+")
NON_CJK_PATTERN = re.compile(r"[^\u4e00-\u9fff\s]+")


def tokenize(text: str) -> list[str]:
    tokens = []
    for segment in CJK_PATTERN.findall(text):
        if jieba is not None:
            tokens.extend(jieba.lcut(segment))
        else:
            if len(segment) <= 2:
                tokens.append(segment)
            else:
                tokens.extend(segment[i : i + 2] for i in range(0, len(segment) - 1))
    for segment in NON_CJK_PATTERN.findall(text):
        tokens.extend(segment.lower().split())
    return tokens


def tokenize_set(text: str) -> set[str]:
    return set(tokenize(text))


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"[。！？；\n]+|(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def smart_truncate(text: str, query: str, max_chars: int = 3200) -> str:
    if len(text) <= max_chars:
        return text
    sentences = split_sentences(text)
    query_terms = set(tokenize(query))
    scored = []
    for sent in sentences:
        sent_terms = set(tokenize(sent))
        score = len(query_terms & sent_terms)
        scored.append((score, sent))
    scored.sort(reverse=True)
    selected = []
    total = 0
    for _, sent in scored:
        if total + len(sent) > max_chars:
            break
        selected.append(sent)
        total += len(sent)
    if not selected:
        return text[:max_chars]
    return "。".join(selected)
