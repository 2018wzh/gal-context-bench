"""Control tag detection and alignment in localization excerpts."""

from __future__ import annotations

import re
from collections.abc import Sequence

_CONTROL_TAG_RE = re.compile(r"<[^<>\r\n]+>|\\n")


def control_tags(line: str) -> list[str]:
    """Return control tokens, including repeats and ruby tags."""
    return _CONTROL_TAG_RE.findall(line)


def without_control_tags(line: str) -> str:
    """Remove control tokens before comparing translated prose."""
    return _CONTROL_TAG_RE.sub("", line)


def matched_control_tags(
    source: Sequence[str], predicted: Sequence[str]
) -> int:
    """Count tokens preserved in the same order on this line."""
    if source == predicted:
        return len(source)
    if not source or not predicted:
        return 0
    best = [0] * (len(predicted) + 1)
    for expected in source:
        diagonal = 0
        for i, actual in enumerate(predicted, 1):
            previous = best[i]
            best[i] = (
                diagonal + 1 if actual == expected else max(best[i - 1], previous)
            )
            diagonal = previous
    return best[-1]
