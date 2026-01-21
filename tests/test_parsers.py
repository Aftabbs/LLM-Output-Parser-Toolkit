"""Unit tests for all parser modules."""

import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pydantic import BaseModel, Field
from typing import List, Optional

from src.utils import extract_json_from_text, extract_xml_from_text, coerce_type
from src.validator import (
    SchemaValidator,
    ValidationRule,
    email_rule,
    url_rule,
    range_rule,
    length_rule,
)


# Test Schemas
class SimpleUser(BaseModel):
    name: str
    age: int


class UserWithEmail(BaseModel):
    name: str
    age: int
    email: str


class Product(BaseModel):
    name: str
    price: float
    in_stock: bool


class Employee(BaseModel):
    name: str
    department: str
    salary: int


# ============================================================
# Utils Tests
# ============================================================


class TestExtractJsonFromText:
    """Tests for JSON extraction utility."""

    def test_direct_json(self):
        """Test parsing direct JSON."""
        text = '{"name": "Alice", "age": 30}'
        result = extract_json_from_text(text)
        assert result == {"name": "Alice", "age": 30}

    def test_json_in_code_block(self):
        """Test extracting JSON from markdown code block."""
        text = """
        Here's the data:
        ```json
        {"name": "Bob", "age": 25}
        ```
        """
        result = extract_json_from_text(text)
        assert result == {"name": "Bob", "age": 25}

    def test_json_in_generic_code_block(self):
        """Test extracting JSON from generic code block."""
        text = """
        ```
        {"name": "Charlie", "age": 35}
        ```
        """
        result = extract_json_from_text(text)
        assert result == {"name": "Charlie", "age": 35}

    def test_json_with_surrounding_text(self):
        """Test extracting JSON with surrounding text."""
        text = """
        The user information is:
        {"name": "David", "age": 40}
        Hope this helps!
        """
        result = extract_json_from_text(text)
        assert result == {"name": "David", "age": 40}

    def test_invalid_json(self):
        """Test handling invalid JSON."""
        text = "This is not JSON at all"
        result = extract_json_from_text(text)
        assert result is None

    def test_nested_json(self):
        """Test parsing nested JSON."""
        text = '{"user": {"name": "Eve", "age": 28}, "active": true}'
        result = extract_json_from_text(text)
        assert result == {"user": {"name": "Eve", "age": 28}, "active": True}


class TestExtractXmlFromText:
    """Tests for XML extraction utility."""

    def test_direct_xml(self):
        """Test extracting direct XML."""
        text = "<user><name>Alice</name><age>30</age></user>"
        result = extract_xml_from_text(text)
        assert result is not None
        assert "<name>Alice</name>" in result

    def test_xml_in_code_block(self):
        """Test extracting XML from code block."""
        text = """
        ```xml
        <user>
            <name>Bob</name>
            <age>25</age>
        </user>
        ```
        """
        result = extract_xml_from_text(text)
        assert result is not None
        assert "<name>Bob</name>" in result

    def test_xml_with_declaration(self):
        """Test XML with declaration."""
        text = '<?xml version="1.0"?><root><item>test</item></root>'
        result = extract_xml_from_text(text)
        assert result is not None
        assert "<?xml" in result


class TestCoerceType:
    """Tests for type coercion utility."""

    def test_string_to_int(self):
        """Test coercing string to int."""
        assert coerce_type("42", int) == 42
        assert coerce_type("25 years old", int) == 25

    def test_string_to_float(self):
        """Test coercing string to float."""
        assert coerce_type("3.14", float) == 3.14
        assert coerce_type("$99.99", float) == 99.99

    def test_string_to_bool(self):
        """Test coercing string to bool."""
        assert coerce_type("true", bool) is True
        assert coerce_type("yes", bool) is True
        assert coerce_type("false", bool) is False
        assert coerce_type("no", bool) is False

    def test_string_to_list(self):
        """Test coercing string to list."""
        result = coerce_type("a, b, c", list)
        assert result == ["a", "b", "c"]

    def test_already_correct_type(self):
        """Test value already of correct type."""
        assert coerce_type(42, int) == 42
        assert coerce_type(3.14, float) == 3.14
        assert coerce_type(True, bool) is True


# ============================================================
# Validator Tests
# ============================================================


class TestSchemaValidator:
    """Tests for schema validation."""

    def test_valid_data(self):
        """Test validating correct data."""
        validator = SchemaValidator(schema=SimpleUser)
        result = validator.validate({"name": "Alice", "age": 30})

        assert result.is_valid is True
        assert result.errors == []
        assert result.validated_model.name == "Alice"
        assert result.validated_model.age == 30

    def test_missing_field(self):
        """Test validation with missing required field."""
        validator = SchemaValidator(schema=SimpleUser)
        result = validator.validate({"name": "Alice"})

        assert result.is_valid is False
        assert len(result.errors) > 0
        assert "age" in str(result.errors)

    def test_wrong_type(self):
        """Test validation with wrong type."""
        validator = SchemaValidator(schema=SimpleUser, coerce_types=False)
        result = validator.validate({"name": "Alice", "age": "thirty"})

        assert result.is_valid is False

    def test_type_coercion(self):
        """Test automatic type coercion."""
        validator = SchemaValidator(schema=SimpleUser, coerce_types=True)
        result = validator.validate({"name": "Alice", "age": "30"})

        assert result.is_valid is True
        assert result.validated_model.age == 30

    def test_json_string_input(self):
        """Test validating JSON string input."""
        validator = SchemaValidator(schema=SimpleUser)
        result = validator.validate('{"name": "Alice", "age": 30}')

        assert result.is_valid is True

    def test_strict_mode_extra_fields(self):
        """Test strict mode rejects extra fields."""
        validator = SchemaValidator(schema=SimpleUser, strict=True)
        result = validator.validate({"name": "Alice", "age": 30, "extra": "field"})

        assert result.is_valid is False
        assert "extra" in str(result.errors).lower()


class TestCustomValidationRules:
    """Tests for custom validation rules."""

    def test_email_rule_valid(self):
        """Test email rule with valid email."""
        validator = SchemaValidator(
            schema=UserWithEmail, custom_rules=[email_rule("email")]
        )
        result = validator.validate(
            {"name": "Alice", "age": 30, "email": "alice@example.com"}
        )

        assert result.is_valid is True

    def test_email_rule_invalid(self):
        """Test email rule with invalid email."""
        validator = SchemaValidator(
            schema=UserWithEmail, custom_rules=[email_rule("email")]
        )
        result = validator.validate(
            {"name": "Alice", "age": 30, "email": "not-an-email"}
        )

        assert result.is_valid is False
        assert "email" in str(result.errors).lower()

    def test_range_rule(self):
        """Test range validation rule."""
        validator = SchemaValidator(
            schema=SimpleUser, custom_rules=[range_rule("age", min_value=18, max_value=100)]
        )

        # Valid age
        result = validator.validate({"name": "Alice", "age": 30})
        assert result.is_valid is True

        # Age too low
        result = validator.validate({"name": "Bob", "age": 15})
        assert result.is_valid is False

    def test_length_rule(self):
        """Test length validation rule."""
        validator = SchemaValidator(
            schema=SimpleUser, custom_rules=[length_rule("name", min_length=2, max_length=50)]
        )

        # Valid length
        result = validator.validate({"name": "Alice", "age": 30})
        assert result.is_valid is True

        # Too short
        result = validator.validate({"name": "A", "age": 30})
        assert result.is_valid is False

    def test_custom_rule(self):
        """Test creating a custom validation rule."""
        rule = ValidationRule(
            name="age_check",
            validator=lambda x: x >= 21,
            error_message="Must be 21 or older",
            field_path="age",
        )

        validator = SchemaValidator(schema=SimpleUser, custom_rules=[rule])

        result = validator.validate({"name": "Alice", "age": 25})
        assert result.is_valid is True

        result = validator.validate({"name": "Bob", "age": 18})
        assert result.is_valid is False

    def test_warning_rule(self):
        """Test warning (non-error) validation rule."""
        rule = ValidationRule(
            name="age_warning",
            validator=lambda x: x >= 21,
            error_message="User is under 21",
            field_path="age",
            is_warning=True,
        )

        validator = SchemaValidator(schema=SimpleUser, custom_rules=[rule])
        result = validator.validate({"name": "Alice", "age": 18})

        assert result.is_valid is True  # Still valid because it's a warning
        assert len(result.warnings) > 0


# ============================================================
# Parser Tests (without LLM calls)
# ============================================================


class TestJSONParserParsing:
    """Tests for JSON parser (parsing only, no LLM)."""

    def test_parse_valid_json(self):
        """Test parsing valid JSON."""
        from src.parsers.json_parser import JSONParser

        # Mock LLM to avoid actual API calls
        class MockLLM:
            def invoke(self, messages):
                class Response:
                    content = '{"name": "Test", "age": 25}'

                return Response()

            def with_structured_output(self, schema):
                raise NotImplementedError()

        parser = JSONParser(schema=SimpleUser, llm=MockLLM(), auto_retry=False)

        result = parser.parse('{"name": "Alice", "age": 30}')

        assert result.success is True
        assert result.validated_data.name == "Alice"
        assert result.validated_data.age == 30

    def test_parse_json_in_code_block(self):
        """Test parsing JSON from code block."""
        from src.parsers.json_parser import JSONParser

        class MockLLM:
            def invoke(self, messages):
                class Response:
                    content = ""

                return Response()

            def with_structured_output(self, schema):
                raise NotImplementedError()

        parser = JSONParser(schema=SimpleUser, llm=MockLLM(), auto_retry=False)

        text = """
        ```json
        {"name": "Bob", "age": 25}
        ```
        """
        result = parser.parse(text)

        assert result.success is True

    def test_parse_invalid_json(self):
        """Test handling invalid JSON."""
        from src.parsers.json_parser import JSONParser

        class MockLLM:
            def invoke(self, messages):
                class Response:
                    content = ""

                return Response()

            def with_structured_output(self, schema):
                raise NotImplementedError()

        parser = JSONParser(schema=SimpleUser, llm=MockLLM(), auto_retry=False)

        result = parser.parse("This is not JSON")

        assert result.success is False
        assert result.error is not None


class TestXMLParserParsing:
    """Tests for XML parser (parsing only, no LLM)."""

    def test_parse_valid_xml(self):
        """Test parsing valid XML."""
        from src.parsers.xml_parser import XMLParser

        class MockLLM:
            def invoke(self, messages):
                class Response:
                    content = ""

                return Response()

        parser = XMLParser(
            schema=SimpleUser, llm=MockLLM(), root_element="user", auto_retry=False
        )

        xml = "<user><name>Alice</name><age>30</age></user>"
        result = parser.parse(xml)

        assert result.success is True
        assert result.validated_data.name == "Alice"
        assert result.validated_data.age == 30

    def test_parse_xml_with_attributes(self):
        """Test parsing XML with attributes."""
        from src.parsers.xml_parser import XMLParser

        class MockLLM:
            def invoke(self, messages):
                class Response:
                    content = ""

                return Response()

        parser = XMLParser(
            schema=SimpleUser, llm=MockLLM(), root_element="user", auto_retry=False
        )

        xml = '<user id="1"><name>Bob</name><age>25</age></user>'
        result = parser.parse(xml)

        assert result.success is True


class TestMarkdownParserParsing:
    """Tests for Markdown parser (parsing only, no LLM)."""

    def test_parse_markdown_table(self):
        """Test parsing markdown table."""
        from src.parsers.markdown_parser import MarkdownParser

        class MockLLM:
            def invoke(self, messages):
                class Response:
                    content = ""

                return Response()

        parser = MarkdownParser(schema=Employee, llm=MockLLM(), auto_retry=False)

        table = """
        | name | department | salary |
        |------|------------|--------|
        | Alice | Engineering | 120000 |
        | Bob | Marketing | 95000 |
        """

        result = parser.parse(table)

        assert result.success is True
        assert len(result.validated_data) == 2
        assert result.validated_data[0].name == "Alice"
        assert result.validated_data[0].salary == 120000

    def test_parse_table_without_outer_pipes(self):
        """Test parsing table without outer pipes."""
        from src.parsers.markdown_parser import MarkdownParser

        class MockLLM:
            def invoke(self, messages):
                class Response:
                    content = ""

                return Response()

        parser = MarkdownParser(schema=Employee, llm=MockLLM(), auto_retry=False)

        table = """
        name | department | salary
        -----|------------|-------
        Charlie | Sales | 85000
        """

        result = parser.parse(table)

        assert result.success is True

    def test_parse_key_value(self):
        """Test parsing key-value format."""
        from src.parsers.markdown_parser import MarkdownParser

        class MockLLM:
            def invoke(self, messages):
                class Response:
                    content = ""

                return Response()

        parser = MarkdownParser(schema=SimpleUser, llm=MockLLM())

        text = """
        **Name**: Alice
        **Age**: 30
        """

        result = parser.parse_key_value(text)

        assert result["Name"] == "Alice"
        assert result["Age"] == 30


# ============================================================
# Integration Tests
# ============================================================


class TestValidatorIntegration:
    """Integration tests combining parsers and validators."""

    def test_parse_and_validate_with_rules(self):
        """Test parsing JSON and applying custom validation."""
        from src.parsers.json_parser import JSONParser

        class MockLLM:
            def invoke(self, messages):
                class Response:
                    content = ""

                return Response()

            def with_structured_output(self, schema):
                raise NotImplementedError()

        parser = JSONParser(schema=UserWithEmail, llm=MockLLM(), auto_retry=False)

        # Parse first
        json_text = '{"name": "Alice", "age": 30, "email": "alice@example.com"}'
        parse_result = parser.parse(json_text)

        assert parse_result.success is True

        # Then apply additional validation
        validator = SchemaValidator(
            schema=UserWithEmail,
            custom_rules=[email_rule("email"), range_rule("age", min_value=18)],
        )

        validation_result = validator.validate(parse_result.data)
        assert validation_result.is_valid is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
