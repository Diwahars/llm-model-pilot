import re

FEATURE_COLUMNS = [
    "token_count",
    "instruction_keyword_count",
    "has_analyze_or_compare",
    "constraint_count",
    "context_provided",
    "output_format_complexity",
]

INSTRUCTION_WORDS = {
    "analyze", "analyse", "compare", "evaluate", "assess", "reason",
    "design", "create", "develop", "investigate", "recommend",
    "justify", "prioritize", "plan", "critique", "synthesize",
    "interpret", "diagnose", "propose", "review", "summarize", "classify",
}

CONSTRAINT_PATTERNS = [
    r"\bmust\b", r"\bshould\b", r"\binclude\b", r"\bexclude\b",
    r"\bonly\b", r"\bexactly\b", r"\bat least\b", r"\bno more than\b",
    r"\bfewer than\b", r"\bwithin\b", r"\bwithout\b", r"\bpreserve\b",
    r"\bwhile\b", r"\bunless\b", r"\bdo not\b", r"\bdon't\b",
    r"\breturn\b", r"\bprovide\b", r"\bstate\b", r"\bkeep\b",
    r"\baccounting for\b", r"\bbalancing\b", r"\bincluding\b",
]

FORMAT_PATTERNS = [
    r"\bjson\b", r"\bxml\b", r"\byaml\b", r"\bcsv\b",
    r"\bmarkdown table\b", r"\btable\b", r"\bbullet points?\b",
    r"\bnumbered list\b", r"\bheadings\b", r"\bschema\b",
    r"\bstructured\b", r"\bseparate sections\b", r"\bstep-by-step\b",
    r"\bexecutive summary\b", r"\bchecklist\b",
]

CONTEXT_PATTERNS = [
    r"\bcontext\s*:", r"\bprovided context\b", r"\bfollowing\b",
    r"\bbelow\b", r"\bsupplied\b", r"\bprovided\b", r"\bthese notes\b",
    r"\bthis text\b", r"\bthis sentence\b", r"\bthis article\b",
    r"\bthis report\b", r"\bthe evidence\b", r"\bthe timeline\b",
    r"\bthe logs\b", r"\bthe data\b", r"\bthe policy\b",
]


def extract_features(prompt: str) -> dict:
    """Extract lightweight, explainable features from a prompt."""
    lower = prompt.lower()
    words = re.findall(r"\b[\w'-]+\b", prompt)

    instruction_count = sum(
        len(re.findall(r"\b" + re.escape(word) + r"\b", lower))
        for word in INSTRUCTION_WORDS
    )
    constraint_count = sum(
        len(re.findall(pattern, lower))
        for pattern in CONSTRAINT_PATTERNS
    )
    format_complexity = sum(
        bool(re.search(pattern, lower))
        for pattern in FORMAT_PATTERNS
    )
    context_provided = int(
        any(re.search(pattern, lower) for pattern in CONTEXT_PATTERNS)
    )

    return {
        # This is a word-count proxy, not a model-specific tokenizer count.
        "token_count": len(words),
        "instruction_keyword_count": instruction_count,
        "has_analyze_or_compare": int(
            bool(re.search(r"\b(analyze|analyse|compare)\b", lower))
        ),
        "constraint_count": constraint_count,
        "context_provided": context_provided,
        "output_format_complexity": format_complexity,
    }
