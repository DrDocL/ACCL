"""
Token Counter Module - Estimate token usage for LLM requests.
"""

import re
from accl.synthetic_generation.settings import MAX_TOKENS_PER_REQUEST, SAFETY_MARGIN

class TokenCounter:
    """
    Estimate token count for text content.
    Note: This is an approximation. Actual token count may vary.
    """

    # Approximate generation planning ratios only
    CHARS_PER_TOKEN_EN = 4
    CHARS_PER_TOKEN_CN = 2

    @classmethod
    def count_tokens(cls, text, language="Chinese"):
        """
        Estimate token count for text.
        """
        if not text:
            return 0

        # Count Chinese characters
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        # Count other characters
        other_chars = len(text) - chinese_chars

        # Estimate tokens
        cn_tokens = chinese_chars / cls.CHARS_PER_TOKEN_CN
        en_tokens = other_chars / cls.CHARS_PER_TOKEN_EN

        return int(cn_tokens + en_tokens)

    @classmethod
    def count_messages_tokens(cls, messages, language="Chinese"):
        """
        Estimate token count for API messages.
        """
        total = 0
        for msg in messages:
            content = msg.get('content', '')
            total += cls.count_tokens(content, language)
            # Add overhead for message structure
            total += 10

        # Add overhead for completion
        total += 100

        return total

    @classmethod
    def is_within_limit(cls, text, rules, language="Chinese", max_tokens=None):
        """
        Check if content + rules are within token limit.
        """
        if max_tokens is None:
            max_tokens = int(MAX_TOKENS_PER_REQUEST * SAFETY_MARGIN)

        text_tokens = cls.count_tokens(text, language)
        rules_tokens = sum(cls.count_tokens(r.get('content', ''), language) for r in rules)

        # Add prompt overhead
        prompt_overhead = 500

        total = text_tokens + rules_tokens + prompt_overhead

        return total <= max_tokens, total
