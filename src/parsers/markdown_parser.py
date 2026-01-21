"""Markdown Parser for extracting structured data from markdown tables and lists."""

import re
from typing import Type, TypeVar, Optional, Any, List
from pydantic import BaseModel, ValidationError
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel

from ..utils import get_llm, LLMConfig

T = TypeVar("T", bound=BaseModel)


class MarkdownParseResult(BaseModel):
    """Result of a Markdown parsing operation."""

    success: bool
    data: Optional[List[dict]] = None
    validated_data: Optional[List[Any]] = None
    error: Optional[str] = None
    raw_output: str = ""
    attempts: int = 1


class MarkdownParser:
    """
    Parser for extracting and validating data from Markdown tables.

    Converts markdown tables to lists of dictionaries and validates
    against Pydantic schemas.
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
        Initialize the Markdown parser.

        Args:
            schema: Pydantic model class defining the expected row structure.
            llm: Optional pre-configured LLM instance.
            llm_config: Optional LLM configuration.
            auto_retry: Whether to automatically retry on parse failures.
            max_retries: Maximum number of retry attempts.
        """
        self.schema = schema
        self.llm = llm or get_llm(llm_config)
        self.auto_retry = auto_retry
        self.max_retries = max_retries

    def parse(self, text: str) -> MarkdownParseResult:
        """
        Parse markdown table from text and validate against schema.

        Args:
            text: Raw text containing a markdown table.

        Returns:
            MarkdownParseResult with success status and parsed data.
        """
        attempts = 0
        last_error = None
        raw_output = text

        while attempts < (self.max_retries if self.auto_retry else 1):
            attempts += 1

            # Extract table from text
            table_data = self._extract_table(text)

            if table_data is None:
                last_error = "Could not extract valid markdown table from text"
                if self.auto_retry and attempts < self.max_retries:
                    text = self._request_correction(raw_output, last_error)
                continue

            # Validate each row against schema
            try:
                validated_rows = []
                for i, row in enumerate(table_data):
                    try:
                        validated = self.schema.model_validate(row)
                        validated_rows.append(validated)
                    except ValidationError as e:
                        raise ValidationError.from_exception_data(
                            f"Row {i + 1} validation failed",
                            e.errors(),
                        )

                return MarkdownParseResult(
                    success=True,
                    data=table_data,
                    validated_data=validated_rows,
                    raw_output=raw_output,
                    attempts=attempts,
                )

            except ValidationError as e:
                last_error = str(e)
                if self.auto_retry and attempts < self.max_retries:
                    text = self._request_correction(raw_output, last_error)
                continue

        return MarkdownParseResult(
            success=False,
            error=last_error,
            raw_output=raw_output,
            attempts=attempts,
        )

    def _extract_table(self, text: str) -> Optional[List[dict]]:
        """
        Extract markdown table and convert to list of dictionaries.

        Handles:
        - Standard markdown tables with | delimiters
        - Tables with or without outer | characters
        - Alignment rows (---) are automatically skipped
        """
        lines = text.strip().split("\n")

        # Find table lines (lines containing |)
        table_lines = []
        for line in lines:
            line = line.strip()
            if "|" in line:
                table_lines.append(line)

        if len(table_lines) < 2:
            return None

        # Parse header
        header_line = table_lines[0]
        headers = self._parse_row(header_line)

        if not headers:
            return None

        # Parse data rows (skip separator row)
        data_rows = []
        for line in table_lines[1:]:
            # Skip separator rows (only dashes, colons, pipes, spaces)
            if re.match(r"^[\s|:\-]+$", line):
                continue

            row_values = self._parse_row(line)
            if row_values and len(row_values) == len(headers):
                row_dict = {}
                for header, value in zip(headers, row_values):
                    row_dict[header] = self._coerce_value(value)
                data_rows.append(row_dict)

        return data_rows if data_rows else None

    def _parse_row(self, line: str) -> List[str]:
        """Parse a single markdown table row."""
        # Remove leading/trailing | if present
        line = line.strip()
        if line.startswith("|"):
            line = line[1:]
        if line.endswith("|"):
            line = line[:-1]

        # Split by | and strip whitespace
        cells = [cell.strip() for cell in line.split("|")]

        return cells

    def _coerce_value(self, value: str) -> Any:
        """Attempt basic type coercion for string values."""
        value = value.strip()

        # Try boolean
        if value.lower() in ("true", "false"):
            return value.lower() == "true"

        # Try integer
        try:
            if "." not in value:
                return int(value)
        except ValueError:
            pass

        # Try float
        try:
            return float(value)
        except ValueError:
            pass

        return value

    def generate_and_parse(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> MarkdownParseResult:
        """
        Generate markdown table from LLM and parse it.

        Args:
            prompt: User prompt for the LLM.
            system_prompt: Optional system prompt.

        Returns:
            MarkdownParseResult with success status and parsed data.
        """
        attempts = 0
        last_error = None
        raw_output = ""

        # Build example table from schema
        example_table = self._generate_table_example()

        default_system = f"""You are a helpful assistant that outputs data in markdown table format.
Always respond with a valid markdown table that matches this structure:
{example_table}

Output ONLY the markdown table, no explanations."""

        full_system_prompt = system_prompt or default_system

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

        return MarkdownParseResult(
            success=False,
            error=last_error,
            raw_output=raw_output,
            attempts=attempts,
        )

    def _generate_table_example(self) -> str:
        """Generate an example markdown table from the schema."""
        headers = list(self.schema.model_fields.keys())

        # Header row
        header_row = "| " + " | ".join(headers) + " |"

        # Separator row
        separator = "| " + " | ".join(["---"] * len(headers)) + " |"

        # Example data row
        example_values = []
        for field_name, field_info in self.schema.model_fields.items():
            example_values.append(self._get_example_value(field_info.annotation))

        data_row = "| " + " | ".join(example_values) + " |"

        return f"{header_row}\n{separator}\n{data_row}"

    def _get_example_value(self, field_type: Any) -> str:
        """Get an example value for a field type."""
        type_str = str(field_type)

        if "str" in type_str:
            return "example_string"
        elif "int" in type_str:
            return "123"
        elif "float" in type_str:
            return "123.45"
        elif "bool" in type_str:
            return "true"
        else:
            return "value"

    def _request_correction(self, original_output: str, error: str) -> str:
        """Request a corrected output from the LLM."""
        correction_prompt = self._create_correction_prompt(original_output, error)
        messages = [HumanMessage(content=correction_prompt)]
        response = self.llm.invoke(messages)
        return response.content

    def _create_correction_prompt(self, original_output: str, error: str) -> str:
        """Create a prompt asking the LLM to fix its markdown table output."""
        example_table = self._generate_table_example()

        return f"""Your previous markdown table output was invalid. Please fix it.

Original output:
{original_output}

Error:
{error}

Expected table structure:
{example_table}

Please provide a corrected markdown table that matches the structure exactly. Output ONLY the table, no explanations."""

    def parse_key_value(self, text: str) -> dict:
        """
        Parse key-value pairs from markdown-style text.

        Handles formats like:
        - **Key**: Value
        - Key: Value
        - - Key: Value (list items)

        Args:
            text: Text containing key-value pairs.

        Returns:
            Dictionary of parsed key-value pairs.
        """
        result = {}

        patterns = [
            r"\*\*([^*]+)\*\*:\s*(.+)",  # **Key**: Value
            r"^([^:]+):\s*(.+)$",  # Key: Value
            r"[-*]\s*([^:]+):\s*(.+)",  # - Key: Value
        ]

        for line in text.split("\n"):
            line = line.strip()
            if not line:
                continue

            for pattern in patterns:
                match = re.match(pattern, line)
                if match:
                    key = match.group(1).strip()
                    value = match.group(2).strip()
                    result[key] = self._coerce_value(value)
                    break

        return result
