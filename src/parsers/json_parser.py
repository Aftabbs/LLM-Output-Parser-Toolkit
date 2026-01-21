"""JSON Parser with LangChain structured output and automatic retry."""

import json
from typing import Type, TypeVar, Optional, Any, Union
from pydantic import BaseModel, ValidationError
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel

from ..utils import get_llm, extract_json_from_text, create_correction_prompt, LLMConfig

T = TypeVar("T", bound=BaseModel)


class ParseResult(BaseModel):
    """Result of a parsing operation."""

    success: bool
    data: Optional[dict] = None
    validated_data: Optional[Any] = None
    error: Optional[str] = None
    raw_output: str = ""
    attempts: int = 1


class JSONParser:
    """
    Parser for extracting and validating JSON from LLM outputs.

    Uses LangChain for structured output generation and includes
    automatic retry logic for malformed responses.
    """

    def __init__(
        self,
        schema: Type[T],
        llm: Optional[BaseChatModel] = None,
        llm_config: Optional[LLMConfig] = None,
        auto_retry: bool = True,
        max_retries: int = 3,
        use_structured_output: bool = True,
    ):
        """
        Initialize the JSON parser.

        Args:
            schema: Pydantic model class defining the expected output structure.
            llm: Optional pre-configured LLM instance.
            llm_config: Optional LLM configuration.
            auto_retry: Whether to automatically retry on parse failures.
            max_retries: Maximum number of retry attempts.
            use_structured_output: Whether to use LangChain's structured output feature.
        """
        self.schema = schema
        self.llm = llm or get_llm(llm_config)
        self.auto_retry = auto_retry
        self.max_retries = max_retries
        self.use_structured_output = use_structured_output

        # Create structured LLM if supported
        if use_structured_output:
            try:
                self.structured_llm = self.llm.with_structured_output(schema)
            except (AttributeError, NotImplementedError):
                self.structured_llm = None
                self.use_structured_output = False
        else:
            self.structured_llm = None

    def parse(self, text: str) -> ParseResult:
        """
        Parse JSON from text and validate against schema.

        Args:
            text: Raw text containing JSON data.

        Returns:
            ParseResult with success status and parsed data.
        """
        attempts = 0
        last_error = None
        raw_output = text

        while attempts < (self.max_retries if self.auto_retry else 1):
            attempts += 1

            # Try to extract JSON
            json_data = extract_json_from_text(text)

            if json_data is None:
                last_error = "Could not extract valid JSON from text"
                if self.auto_retry and attempts < self.max_retries:
                    text = self._request_correction(raw_output, last_error)
                continue

            # Validate against schema
            try:
                validated = self.schema.model_validate(json_data)
                return ParseResult(
                    success=True,
                    data=json_data,
                    validated_data=validated,
                    raw_output=raw_output,
                    attempts=attempts,
                )
            except ValidationError as e:
                last_error = str(e)
                if self.auto_retry and attempts < self.max_retries:
                    text = self._request_correction(raw_output, last_error)
                continue

        return ParseResult(
            success=False,
            error=last_error,
            raw_output=raw_output,
            attempts=attempts,
        )

    def generate_and_parse(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> ParseResult:
        """
        Generate structured output from LLM and parse it.

        Args:
            prompt: User prompt for the LLM.
            system_prompt: Optional system prompt.

        Returns:
            ParseResult with success status and parsed data.
        """
        attempts = 0
        last_error = None
        raw_output = ""

        # Build system prompt with schema information
        schema_json = json.dumps(self.schema.model_json_schema(), indent=2)
        default_system = f"""You are a helpful assistant that outputs structured JSON data.
Always respond with valid JSON that matches this schema:
{schema_json}

Output ONLY the JSON, no explanations or markdown formatting."""

        full_system_prompt = system_prompt or default_system

        while attempts < (self.max_retries if self.auto_retry else 1):
            attempts += 1

            try:
                # Try structured output first if available
                if self.structured_llm and attempts == 1:
                    messages = []
                    if full_system_prompt:
                        messages.append(SystemMessage(content=full_system_prompt))
                    messages.append(HumanMessage(content=prompt))

                    result = self.structured_llm.invoke(messages)

                    # Result should already be validated
                    if isinstance(result, self.schema):
                        return ParseResult(
                            success=True,
                            data=result.model_dump(),
                            validated_data=result,
                            raw_output=str(result),
                            attempts=attempts,
                        )

                # Fallback to manual parsing
                messages = []
                if full_system_prompt:
                    messages.append(SystemMessage(content=full_system_prompt))
                messages.append(HumanMessage(content=prompt))

                response = self.llm.invoke(messages)
                raw_output = response.content

                # Parse the response
                parse_result = self.parse(raw_output)

                if parse_result.success:
                    parse_result.attempts = attempts
                    return parse_result

                last_error = parse_result.error

                # Prepare for retry with correction prompt
                if self.auto_retry and attempts < self.max_retries:
                    prompt = create_correction_prompt(
                        raw_output, last_error, self.schema
                    )

            except Exception as e:
                last_error = str(e)
                if self.auto_retry and attempts < self.max_retries:
                    prompt = create_correction_prompt(
                        raw_output or prompt, last_error, self.schema
                    )

        return ParseResult(
            success=False,
            error=last_error,
            raw_output=raw_output,
            attempts=attempts,
        )

    def _request_correction(self, original_output: str, error: str) -> str:
        """
        Request a corrected output from the LLM.

        Args:
            original_output: The malformed output.
            error: Description of the error.

        Returns:
            Corrected output text.
        """
        correction_prompt = create_correction_prompt(
            original_output, error, self.schema
        )

        messages = [HumanMessage(content=correction_prompt)]
        response = self.llm.invoke(messages)

        return response.content

    def parse_streaming(self, text_generator) -> ParseResult:
        """
        Parse JSON from a streaming text generator.

        Accumulates text and attempts parsing when complete.

        Args:
            text_generator: Generator yielding text chunks.

        Returns:
            ParseResult with success status and parsed data.
        """
        accumulated_text = ""

        for chunk in text_generator:
            accumulated_text += chunk

        return self.parse(accumulated_text)
