"""Distance between supplied evidence blocks, after final context truncation."""
from functools import lru_cache
from hashlib import sha256


@lru_cache(maxsize=2)
def tokenizer(path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(path)


def distances(case, packed, blocks, *, separate=False):
    """Unicode positions; count whole intervening tokens in the actual encoded context."""
    info = dict(chapter_span=case["span"], packed_char_gap=None, packed_token_gap=None,
                gap_unit="first to last evidence block, exclusive", status="missing_or_truncated")
    if separate:
        return dict(info, status="separate_encodings")
    info["packed_sha256"] = sha256(packed.encode()).hexdigest()
    if len(blocks) < 2 or any(not b.strip() for b in blocks):
        return info
    cursor = 0
    ends = []
    for b in blocks:
        where = packed.find(b, cursor)
        if where < 0:
            return info
        if packed.count(b) != blocks.count(b):
            return dict(info, status="ambiguous_block")
        cursor = where + len(b)
        ends.append((where, cursor))
    left, right = ends[0][1], ends[-1][0]
    info.update(packed_char_gap=right-left, offsets=ends, status="char_only")
    path = case.get("tokenizer_json")
    if path:
        offsets = tokenizer(path).encode(packed, add_special_tokens=False).offsets
        if not offsets or max(b for a,b in offsets) < cursor:
            return dict(info, status="token_coverage_unverified")
        info.update(packed_token_gap=sum(left <= a < b <= right for a,b in offsets),
                    tokenizer=case.get("tokenizer_id", "local"), status="both")
    return info
