"""Deterministic deduplication and case/section diversity limits."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from typing import Any


def diversify(results: Iterable[Any], max_total: int = 8, max_per_case: int = 3, max_per_section: int = 2) -> list[Any]:
    selected, seen, cases, sections = [], set(), Counter(), Counter()
    for result in results:
        get = result.get if isinstance(result, dict) else lambda name: getattr(result, name, None)
        identity = (get("chunk_id"), re.sub(r"\s+", " ", (get("text") or "").strip().lower()))
        case_id, section = get("case_id"), get("section") or ""
        if identity in seen or cases[case_id] >= max_per_case or sections[(case_id, section)] >= max_per_section:
            continue
        selected.append(result)
        seen.add(identity)
        cases[case_id] += 1
        sections[(case_id, section)] += 1
        if len(selected) >= max_total:
            break
    return selected


deduplicate_and_diversify = diversify