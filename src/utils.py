"""Utility functions and LLM configuration for the parser toolkit."""

import os
import re
import json
from typing import Optional, Type, Any
from dataclasses import dataclass, field
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_core.language_models import BaseChatModel


@dataclass
class LLMConfig:
    """Configuration for LLM connection."""

    api_key: Optional[str] = None
    model: str = "openai/gpt-oss-120b"
    temperature: float = 0.0
    max_tokens: int = 4096
    max_retries: int = 3

    def __post_init__(self):
        if self.api_key is None:
            self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Set it via environment variable or pass api_key parameter."
            )


def get_llm(config: Optional[LLMConfig] = None) -> BaseChatModel:
    """
    Create and return a configured LLM instance using Groq.

    Args:
        config: Optional LLMConfig. If not provided, uses defaults with env vars.

    Returns:
        Configured ChatGroq instance.
    """
    if config is None:
        config = LLMConfig()

    return ChatGroq(
        api_key=config.api_key,
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        max_retries=config.max_retries,
    )


def extract_json_from_text(text: str) -> Optional[dict]:
    """
    Extract JSON from text that may contain markdown code blocks or extra content.

    Args:
        text: Raw text potentially containing JSON.

    Returns:
        Parsed JSON dict or None if extraction fails.
    """
    # Try direct parsing first
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Try extracting from markdown code blocks
    patterns = [
        r"```json\s*([\s\S]*?)\s*```",
        r"```\s*([\s\S]*?)\s*```",
        r"\{[\s\S]*\}",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            try:
                json_str = match.group(1) if "```" in pattern else match.group(0)
                return json.loads(json_str.strip())
            except (json.JSONDecodeError, IndexError):
                continue

    return None


def extract_xml_from_text(text: str) -> Optional[str]:
    """
    Extract XML content from text that may contain extra content.

    Args:
        text: Raw text potentially containing XML.

    Returns:
        Extracted XML string or None.
    """
    # Try extracting from markdown code blocks
    patterns = [
        r"```xml\s*([\s\S]*?)\s*```",
        r"```\s*([\s\S]*?)\s*```",
        r"<\?xml[\s\S]*",
        r"<[a-zA-Z][\s\S]*>[\s\S]*</[a-zA-Z]+>",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1) if "```" in pattern else match.group(0)

    return text.strip() if text.strip().startswith("<") else None


def coerce_type(value: Any, target_type: Type) -> Any:
    """
    Attempt to coerce a value to the target type.

    Args:
        value: Value to coerce.
        target_type: Target Python type.

    Returns:
        Coerced value.

    Raises:
        ValueError: If coercion fails.
    """
    if isinstance(value, target_type):
        return value

    if target_type == bool:
        if isinstance(value, str):
            return value.lower() in ("true", "yes", "1", "on")
        return bool(value)

    if target_type == int:
        if isinstance(value, str):
            # Handle strings like "25 years" -> 25
            match = re.search(r"-?\d+", value)
            if match:
                return int(match.group())
        return int(value)

    if target_type == float:
        if isinstance(value, str):
            match = re.search(r"-?\d+\.?\d*", value)
            if match:
                return float(match.group())
        return float(value)

    if target_type == str:
        return str(value)

    if target_type == list and isinstance(value, str):
        # Try parsing as JSON array
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass
        # Split by comma as fallback
        return [v.strip() for v in value.split(",")]

    raise ValueError(f"Cannot coerce {type(value).__name__} to {target_type.__name__}")


def create_correction_prompt(
    original_output: str,
    error_message: str,
    schema: Type[BaseModel]
) -> str:
    """
    Create a prompt asking the LLM to fix its output.

    Args:
        original_output: The malformed output.
        error_message: Description of what went wrong.
        schema: The expected Pydantic schema.

    Returns:
        Correction prompt string.
    """
    schema_json = schema.model_json_schema()

    return f"""Your previous output was invalid. Please fix it.

Original output:
{original_output}

Error:
{error_message}

Expected schema:
{json.dumps(schema_json, indent=2)}

Please provide a corrected response that matches the schema exactly. Output ONLY valid JSON, no explanations."""
