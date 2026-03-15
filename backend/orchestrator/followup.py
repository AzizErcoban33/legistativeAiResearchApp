import re
from typing import Dict, List, Optional


ORDINAL_MAP = {
    "first": 0,
    "second": 1,
    "third": 2,
    "fourth": 3,
    "fifth": 4,
}


def resolve_followup(query: str, previous_docs: List[Dict]) -> Optional[Dict]:
    lowered = query.lower()

    for word, idx in ORDINAL_MAP.items():
        if re.search(rf"\b{word}\b", lowered):
            if 0 <= idx < len(previous_docs):
                return previous_docs[idx]

    return None