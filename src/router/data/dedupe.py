"""Group exact and near-duplicate prompts before creating any split."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from datasketch import MinHash, MinHashLSH

_CHOICE = re.compile(r"(?m)^\s*(?:\(([A-Z])\)|([A-Z])[.)])[^\S\n]+")
_ANSWER_CUE = re.compile(r"(?im)^\s*(?:let.s think step by step\b.*|(?:#+\s*)?(?:the\s+)?answer\s*:)\s*$")
_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def normalize(text: str) -> str:
    """Normalize Unicode, case and whitespace for matching prompts."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _dedupe_text(prompt: str, origin: str) -> str:
    """Preserve the task context and canonicalize a trailing answer-choice block."""
    prompt = unicodedata.normalize("NFKC", prompt)
    origin = unicodedata.normalize("NFKC", origin).strip()
    start = prompt.rfind(origin) if origin else -1
    choices = list(_CHOICE.finditer(prompt, max(start, 0)))
    if len(choices) < 2:
        return normalize(prompt)
    # A last A) option starts the final question when a template has examples.
    offset = max(
        (index for index, match in enumerate(choices) if (match[1] or match[2]) == "A"),
        default=0,
    )
    choices = choices[offset:]
    labels = [match[1] or match[2] for match in choices]
    if len(labels) < 2 or labels != [chr(ord("A") + index) for index in range(len(labels))]:
        return normalize(prompt)
    ends = [match.start() for match in choices[1:]] + [len(prompt)]
    options = [
        normalize(_ANSWER_CUE.sub("", prompt[match.end():end]))
        for match, end in zip(choices, ends)
    ]
    if not all(options):
        return normalize(prompt)
    stem = normalize(prompt[:choices[0].start()])
    return "\n".join([stem, *sorted(options)])


def _shingles(text: str) -> frozenset[str]:
    tokens = _TOKEN.findall(text)
    if len(tokens) < 3:
        return frozenset({text})
    return frozenset(" ".join(tokens[index:index + 3]) for index in range(len(tokens) - 2))


def _similar(first: frozenset[str], second: frozenset[str], threshold: float) -> bool:
    overlap = len(first & second)
    return overlap >= threshold * (len(first) + len(second) - overlap)


@dataclass(frozen=True)
class DedupeResult:
    """Ordered retained indices and the number of removals at each step."""

    keep: list[int]
    exact_removed: int
    near_removed: int


def deduplicate(
    prompts: Sequence[str],
    origins: Sequence[str],
    coverage: Sequence[int],
    *,
    threshold: float,
    num_perm: int,
    seed: int,
) -> DedupeResult:
    """Retain the most completely observed query in each duplicate group."""
    if not 0 < threshold <= 1 or num_perm < 16:
        raise ValueError("Deduplication requires a threshold in (0, 1] and at least 16 permutations")
    canonical = [_dedupe_text(prompt, origin) for prompt, origin in zip(prompts, origins, strict=True)]
    parents = list(range(len(prompts)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def merge(first: int, second: int) -> None:
        parents[root(second)] = root(first)

    exact: dict[tuple[str, str], int] = {}
    representatives: list[int] = []
    for index, text in enumerate(canonical):
        keys = (("prompt", normalize(prompts[index])), ("content", text))
        matches = [exact[key] for key in keys if key in exact]
        if not matches:
            representatives.append(index)
        for match in matches:
            merge(match, index)
        for key in keys:
            exact.setdefault(key, index)

    exact_groups = len({root(index) for index in range(len(prompts))})
    lsh = MinHashLSH(threshold=max(0.1, threshold - 0.15), num_perm=num_perm)
    indexed: dict[int, tuple[frozenset[str], frozenset[str]]] = {}
    for index in representatives:
        shingles = _shingles(canonical[index])
        stem = _shingles(normalize(origins[index]) or canonical[index])
        signature = MinHash(num_perm=num_perm, seed=seed)
        signature.update_batch([token.encode() for token in shingles])
        for candidate in lsh.query(signature):
            other, other_stem = indexed[candidate]
            if _similar(shingles, other, threshold) and _similar(stem, other_stem, threshold):
                merge(candidate, index)
        lsh.insert(index, signature)
        indexed[index] = shingles, stem

    best: dict[int, int] = {}
    for index in range(len(prompts)):
        group = root(index)
        if group not in best or coverage[index] > coverage[best[group]]:
            best[group] = index
    keep = sorted(best.values())
    return DedupeResult(keep, len(prompts) - exact_groups, exact_groups - len(keep))
