QUALITY_THRESHOLDS = {
    "extraction": {"method": "field_coverage", "minimum_score": 1.0},
    "summarization": {"method": "llm_judge", "minimum_score": 4.0},
    "classification": {"method": "exact_label_match", "minimum_score": 1.0},
    "general": {"method": "llm_judge", "minimum_score": 4.0},
}

REFERENCE_MODEL_KEY = "openai-gpt-4o"