import random
from typing import Iterable, List

from .models import RuleTarget


def sample_non_compliant_ratio(seed: int) -> float:
    random_value = random.Random(seed).random()
    return min(0.30, random_value * random_value * 0.45)


def sample_rule_targets(rule_ids: Iterable[str], seed: int) -> List[RuleTarget]:
    ordered_rule_ids = list(rule_ids)
    if not ordered_rule_ids:
        return []

    shuffled_indices = list(range(len(ordered_rule_ids)))
    random.Random(seed).shuffle(shuffled_indices)

    non_compliant_ratio = sample_non_compliant_ratio(seed)
    non_compliant_count = min(len(shuffled_indices), int(round(len(shuffled_indices) * non_compliant_ratio)))
    non_compliant_indices = set(shuffled_indices[:non_compliant_count])

    return [
        RuleTarget(
            rule_id=rule_id,
            target_status="non_compliant" if idx in non_compliant_indices else "compliant",
        )
        for idx, rule_id in enumerate(ordered_rule_ids)
    ]
