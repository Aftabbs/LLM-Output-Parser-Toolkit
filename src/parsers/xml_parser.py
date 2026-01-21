"""XML Parser with automatic conversion to schema-validated objects."""

import re
from typing import Type, TypeVar, Optional, Any
from pydantic import BaseModel, ValidationError
import xmltodict
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel

from ..utils import get_llm, extract_xml_from_text, LLMConfig

T = TypeVar("T", bound=BaseModel)


class XMLParseResult(BaseModel):
    """Result of an XML parsing operation."""

    success: bool
    data: Optional[dict] = None
    validated_data: Optional[Any] = None
    error: Optional[str] = None
    raw_output: str = ""
    attempts: int = 1


class XMLParser:
    """
    Parser for extracting and validating XML from LLM outputs.

    Converts XML to dictionaries and validates against Pydantic schemas.
    """

    def __init__(
        self,
        schema: Type[T],
        llm: Optional[BaseChatModel] = None,
        llm_config: Optional[LLMConfig] = None,
        auto_retry: bool = True,
        max_retries: int = 3,
        root_element: Optional[str] = None,
    ):
        """
        Initialize the XML parser.

        Args:
            schema: Pydantic model class defining the expected output structure.
            llm: Optional pre-configured LLM instance.
            llm_config: Optional LLM configuration.
            auto_retry: Whether to automatically retry on parse failures.
            max_retries: Maximum number of retry attempts.
            root_element: Expected root element name. If None, uses schema class name.
        """
        self.schema = schema
        self.llm = llm or get_llm(llm_config)
        self.auto_retry = auto_retry
        self.max_retries = max_retries
        self.root_element = root_element or schema.__name__

    def parse(self, text: str) -> XMLParseResult:
        """
        Parse XML from text and validate against schema.

        Args:
            text: Raw text containing XML data.

        Returns:
            XMLParseResult with success status and parsed data.
        """
        attempts = 0
        last_error = None
        raw_output = text

        while attempts < (self.max_retries if self.auto_retry else 1):
            attempts += 1

            # Extract XML from text
            xml_content = extract_xml_from_text(text)

            if xml_content is None:
                last_error = "Could not extract valid XML from text"
                if self.auto_retry and attempts < self.max_retries:
                    text = self._request_correction(raw_output, last_error)
                continue

            # Parse XML to dict
            try:
                parsed_dict = xmltodict.parse(xml_content)

                # Handle root element
                if self.root_element in parsed_dict:
                    data = parsed_dict[self.root_element]
                elif len(parsed_dict) == 1:
                    # Use the only root element
                    data = list(parsed_dict.values())[0]
                else:
                    data = parsed_dict

                # Convert xmltodict's OrderedDict and handle @attributes
                data = self._normalize_dict(data)

            except Exception as e:
                last_error = f"XML parsing error: {str(e)}"
                if self.auto_retry and attempts < self.max_retries:
                    text = self._request_correction(raw_output, last_error)
                continue

            # Validate against schema
            try:
                validated = self.schema.model_validate(data)
                return XMLParseResult(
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

        return XMLParseResult(
            success=False,
            error=last_error,
            raw_output=raw_output,
            attempts=attempts,
        )

    def _normalize_dict(self, data: Any) -> Any:
        """
        Normalize xmltodict output to regular Python types.

        Handles:
        - OrderedDict to dict conversion
        - @attribute prefix removal
        - #text extraction
        - Type coercion for common patterns
        """
        if isinstance(data, dict):
            result = {}
            for key, value in data.items():
                # Remove @ prefix from attributes
                clean_key = key.lstrip("@") if key.startswith("@") else key

                # Handle #text (text content with attributes)
                if key == "#text":
                    return self._coerce_value(value)

                result[clean_key] = self._normalize_dict(value)
            return result

        elif isinstance(data, list):
            return [self._normalize_dict(item) for item in data]

        else:
            return self._coerce_value(data)

    def _coerce_value(self, value: Any) -> Any:
        """Attempt basic type coercion for string values."""
        if not isinstance(value, str):
            return value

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
    ) -> XMLParseResult:
        """
        Generate XML output from LLM and parse it.

        Args:
            prompt: User prompt for the LLM.
            system_prompt: Optional system prompt.

        Returns:
            XMLParseResult with success status and parsed data.
        """
        attempts = 0
        last_error = None
        raw_output = ""

        # Build expected XML structure example from schema
        schema_fields = self.schema.model_fields
        example_xml = self._generate_xml_example()

        default_system = f"""You are a helpful assistant that outputs structured XML data.
Always respond with valid XML that matches this structure:
{example_xml}

Output ONLY the XML, no explanations or markdown formatting."""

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

        return XMLParseResult(
            success=False,
            error=last_error,
            raw_output=raw_output,
            attempts=attempts,
        )

    def _generate_xml_example(self) -> str:
        """Generate an example XML structure from the schema."""
        lines = [f"<{self.root_element}>"]

        for field_name, field_info in self.schema.model_fields.items():
            field_type = field_info.annotation
            example_value = self._get_example_value(field_type)
            lines.append(f"  <{field_name}>{example_value}</{field_name}>")

        lines.append(f"</{self.root_element}>")
        return "\n".join(lines)

    def _get_example_value(self, field_type: Any) -> str:
        """Get an example value for a field type."""
        type_str = str(field_type)

        if "str" in type_str:
            return "string_value"
        elif "int" in type_str:
            return "123"
        elif "float" in type_str:
            return "123.45"
        elif "bool" in type_str:
            return "true"
        elif "list" in type_str.lower():
            return "item1, item2"
        else:
            return "value"

    def _request_correction(self, original_output: str, error: str) -> str:
        """Request a corrected output from the LLM."""
        correction_prompt = self._create_correction_prompt(original_output, error)
        messages = [HumanMessage(content=correction_prompt)]
        response = self.llm.invoke(messages)
        return response.content

    def _create_correction_prompt(self, original_output: str, error: str) -> str:
        """Create a prompt asking the LLM to fix its XML output."""
        example_xml = self._generate_xml_example()

        return f"""Your previous XML output was invalid. Please fix it.

Original output:
{original_output}

Error:
{error}

Expected XML structure:
{example_xml}

Please provide a corrected response that matches the structure exactly. Output ONLY valid XML, no explanations."""
