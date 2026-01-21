"""Base Parser class for creating custom parsers."""

from abc import ABC, abstractmethod
from typing import Type, TypeVar, Optional, Any, Generic
from pydantic import BaseModel
from langchain_core.language_models import BaseChatModel

from ..utils import get_llm, LLMConfig

T = TypeVar("T", bound=BaseModel)


class BaseParseResult(BaseModel):
    """Base result class for parsing operations."""

    success: bool
    data: Optional[Any] = None
    validated_data: Optional[Any] = None
    error: Optional[str] = None
    raw_output: str = ""
    attempts: int = 1


class BaseParser(ABC, Generic[T]):
    """
    Abstract base class for creating custom parsers.

    Extend this class to create parsers for custom output formats.
    Provides common functionality like LLM integration and retry logic.
    """

    def __init__(
        self,
        schema: Type[T],
        llm: Optional[BaseChatModel] = None,
        llm_config: Optional[LLMConfig] = None,
        auto_retry: bool = True,
        max_retries: int = 3,
    ):
        """
        Initialize the base parser.

        Args:
            schema: Pydantic model class defining the expected output structure.
            llm: Optional pre-configured LLM instance.
            llm_config: Optional LLM configuration.
            auto_retry: Whether to automatically retry on parse failures.
            max_retries: Maximum number of retry attempts.
        """
        self.schema = schema
        self.llm = llm or get_llm(llm_config)
        self.auto_retry = auto_retry
        self.max_retries = max_retries

    @abstractmethod
    def parse(self, text: str) -> BaseParseResult:
        """
        Parse text and validate against schema.

        Must be implemented by subclasses.

        Args:
            text: Raw text to parse.

        Returns:
            ParseResult with success status and parsed data.
        """
        pass

    @abstractmethod
    def extract(self, text: str) -> Optional[Any]:
        """
        Extract structured data from text.

        Must be implemented by subclasses.

        Args:
            text: Raw text containing data.

        Returns:
            Extracted data or None if extraction fails.
        """
        pass

    @abstractmethod
    def get_format_instructions(self) -> str:
        """
        Get instructions for the LLM on how to format output.

        Must be implemented by subclasses.

        Returns:
            String containing format instructions.
        """
        pass

    def generate_and_parse(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> BaseParseResult:
        """
        Generate output from LLM and parse it.

        Default implementation that can be overridden.

        Args:
            prompt: User prompt for the LLM.
            system_prompt: Optional system prompt.

        Returns:
            ParseResult with success status and parsed data.
        """
        from langchain_core.messages import HumanMessage, SystemMessage

        attempts = 0
        last_error = None
        raw_output = ""

        format_instructions = self.get_format_instructions()
        full_system_prompt = system_prompt or f"""You are a helpful assistant.
{format_instructions}

Output ONLY the requested format, no explanations."""

        while attempts < (self.max_retries if self.auto_retry else 1):
            attempts += 1

            try:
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

                # Prepare for retry
                if self.auto_retry and attempts < self.max_retries:
                    prompt = self._create_correction_prompt(raw_output, last_error)

            except Exception as e:
                last_error = str(e)
                if self.auto_retry and attempts < self.max_retries:
                    prompt = self._create_correction_prompt(
                        raw_output or prompt, last_error
                    )

        return BaseParseResult(
            success=False,
            error=last_error,
            raw_output=raw_output,
            attempts=attempts,
        )

    def _create_correction_prompt(self, original_output: str, error: str) -> str:
        """
        Create a prompt asking the LLM to fix its output.

        Can be overridden by subclasses for custom correction prompts.

        Args:
            original_output: The malformed output.
            error: Description of the error.

        Returns:
            Correction prompt string.
        """
        format_instructions = self.get_format_instructions()

        return f"""Your previous output was invalid. Please fix it.

Original output:
{original_output}

Error:
{error}

{format_instructions}

Please provide a corrected response. Output ONLY the requested format, no explanations."""

    def validate(self, data: Any) -> T:
        """
        Validate data against the schema.

        Args:
            data: Data to validate.

        Returns:
            Validated Pydantic model instance.

        Raises:
            ValidationError: If validation fails.
        """
        return self.schema.model_validate(data)


class YAMLParser(BaseParser[T]):
    """
    Parser for YAML formatted LLM outputs.

    Example custom parser implementation.
    """

    def parse(self, text: str) -> BaseParseResult:
        """Parse YAML from text and validate against schema."""
        import yaml
        from pydantic import ValidationError

        attempts = 0
        last_error = None
        raw_output = text

        while attempts < (self.max_retries if self.auto_retry else 1):
            attempts += 1

            # Extract YAML
            yaml_content = self.extract(text)

            if yaml_content is None:
                last_error = "Could not extract valid YAML from text"
                if self.auto_retry and attempts < self.max_retries:
                    text = self._request_correction(raw_output, last_error)
                continue

            # Parse YAML
            try:
                data = yaml.safe_load(yaml_content)
            except yaml.YAMLError as e:
                last_error = f"YAML parsing error: {str(e)}"
                if self.auto_retry and attempts < self.max_retries:
                    text = self._request_correction(raw_output, last_error)
                continue

            # Validate
            try:
                validated = self.schema.model_validate(data)
                return BaseParseResult(
                    success=True,
                    data=data,
                    validated_data=validated,
                    raw_output=raw_output,
                    attempts=attempts,
                )
            except ValidationError as e:
                last_error = str(e)
                if self.auto_retry and attempts < self.max_retries:
                    text = self._request_correction(raw_output, last_error)
                continue

        return BaseParseResult(
            success=False,
            error=last_error,
            raw_output=raw_output,
            attempts=attempts,
        )

    def extract(self, text: str) -> Optional[str]:
        """Extract YAML content from text."""
        import re

        # Try extracting from markdown code blocks
        patterns = [
            r"```yaml\s*([\s\S]*?)\s*```",
            r"```yml\s*([\s\S]*?)\s*```",
            r"```\s*([\s\S]*?)\s*```",
        ]

        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1).strip()

        # Return as-is if it looks like YAML (starts with key:)
        text = text.strip()
        if re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*:", text, re.MULTILINE):
            return text

        return None

    def get_format_instructions(self) -> str:
        """Get YAML format instructions."""
        import json

        schema_json = self.schema.model_json_schema()

        return f"""Output your response as valid YAML that matches this schema:
{json.dumps(schema_json, indent=2)}"""

    def _request_correction(self, original_output: str, error: str) -> str:
        """Request a corrected output from the LLM."""
        from langchain_core.messages import HumanMessage

        correction_prompt = self._create_correction_prompt(original_output, error)
        messages = [HumanMessage(content=correction_prompt)]
        response = self.llm.invoke(messages)
        return response.content


class CSVParser(BaseParser[T]):
    """
    Parser for CSV formatted LLM outputs.

    Another example custom parser implementation.
    """

    def __init__(
        self,
        schema: Type[T],
        llm: Optional[BaseChatModel] = None,
        llm_config: Optional[LLMConfig] = None,
        auto_retry: bool = True,
        max_retries: int = 3,
        delimiter: str = ",",
    ):
        """Initialize CSV parser with optional delimiter."""
        super().__init__(schema, llm, llm_config, auto_retry, max_retries)
        self.delimiter = delimiter

    def parse(self, text: str) -> BaseParseResult:
        """Parse CSV from text and validate against schema."""
        import csv
        import io
        from pydantic import ValidationError

        attempts = 0
        last_error = None
        raw_output = text

        while attempts < (self.max_retries if self.auto_retry else 1):
            attempts += 1

            # Extract CSV
            csv_content = self.extract(text)

            if csv_content is None:
                last_error = "Could not extract valid CSV from text"
                if self.auto_retry and attempts < self.max_retries:
                    text = self._request_correction(raw_output, last_error)
                continue

            # Parse CSV
            try:
                reader = csv.DictReader(
                    io.StringIO(csv_content), delimiter=self.delimiter
                )
                rows = list(reader)

                if not rows:
                    last_error = "CSV has no data rows"
                    if self.auto_retry and attempts < self.max_retries:
                        text = self._request_correction(raw_output, last_error)
                    continue

            except csv.Error as e:
                last_error = f"CSV parsing error: {str(e)}"
                if self.auto_retry and attempts < self.max_retries:
                    text = self._request_correction(raw_output, last_error)
                continue

            # Validate each row
            try:
                validated_rows = []
                for i, row in enumerate(rows):
                    # Coerce values
                    coerced_row = {k: self._coerce_value(v) for k, v in row.items()}
                    validated = self.schema.model_validate(coerced_row)
                    validated_rows.append(validated)

                return BaseParseResult(
                    success=True,
                    data=rows,
                    validated_data=validated_rows,
                    raw_output=raw_output,
                    attempts=attempts,
                )

            except ValidationError as e:
                last_error = str(e)
                if self.auto_retry and attempts < self.max_retries:
                    text = self._request_correction(raw_output, last_error)
                continue

        return BaseParseResult(
            success=False,
            error=last_error,
            raw_output=raw_output,
            attempts=attempts,
        )

    def extract(self, text: str) -> Optional[str]:
        """Extract CSV content from text."""
        import re

        # Try extracting from markdown code blocks
        patterns = [
            r"```csv\s*([\s\S]*?)\s*```",
            r"```\s*([\s\S]*?)\s*```",
        ]

        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1).strip()

        # Return as-is if it looks like CSV
        text = text.strip()
        lines = text.split("\n")
        if len(lines) >= 2 and self.delimiter in lines[0]:
            return text

        return None

    def get_format_instructions(self) -> str:
        """Get CSV format instructions."""
        headers = list(self.schema.model_fields.keys())
        header_row = self.delimiter.join(headers)

        return f"""Output your response as valid CSV with these columns:
{header_row}

Include a header row followed by data rows."""

    def _coerce_value(self, value: str) -> Any:
        """Attempt basic type coercion for string values."""
        value = value.strip()

        if value.lower() in ("true", "false"):
            return value.lower() == "true"

        try:
            if "." not in value:
                return int(value)
        except ValueError:
            pass

        try:
            return float(value)
        except ValueError:
            pass

        return value

    def _request_correction(self, original_output: str, error: str) -> str:
        """Request a corrected output from the LLM."""
        from langchain_core.messages import HumanMessage

        correction_prompt = self._create_correction_prompt(original_output, error)
        messages = [HumanMessage(content=correction_prompt)]
        response = self.llm.invoke(messages)
        return response.content
