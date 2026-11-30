"""Version the prompt text shared by feature extraction and serving."""

PROMPT_FORMAT_VERSION = "raw-text-v1"


def format_prompt(text: str) -> str:
    """Preserve the model-facing prompt exactly, including whitespace."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected nonempty prompt text")
    return text
