"""
LLM Output Parser - Usage Examples

This file demonstrates how to use the LLM Output Parser toolkit
with Groq API, LangChain, and LangGraph.

Before running, set your GROQ_API_KEY environment variable:
    export GROQ_API_KEY=your_api_key_here

Or create a .env file with:
    GROQ_API_KEY=your_api_key_here
"""

import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pydantic import BaseModel, Field
from typing import List, Optional

from src.utils import LLMConfig, get_llm
from src.parsers.json_parser import JSONParser
from src.parsers.xml_parser import XMLParser
from src.parsers.markdown_parser import MarkdownParser
from src.parsers.custom_parser import YAMLParser, CSVParser
from src.validator import SchemaValidator, email_rule, range_rule
from src.retry_handler import RetryHandler, RetryConfig, ConversationalRetryHandler
from schemas.example_schemas import UserProfile, ProductInfo, SentimentAnalysis


def example_1_basic_json_parsing():
    """Example 1: Basic JSON parsing with schema validation."""
    print("\n" + "=" * 60)
    print("Example 1: Basic JSON Parsing")
    print("=" * 60)

    # Define a custom schema
    class Person(BaseModel):
        name: str
        age: int
        city: str

    # Create parser with auto-retry enabled
    parser = JSONParser(schema=Person, auto_retry=True, max_retries=3)

    # Parse JSON from raw text (could be LLM output)
    raw_text = """
    Here's the information:
    ```json
    {
        "name": "John Doe",
        "age": 30,
        "city": "New York"
    }
    ```
    """

    result = parser.parse(raw_text)

    print(f"Success: {result.success}")
    print(f"Parsed Data: {result.data}")
    print(f"Validated Model: {result.validated_data}")
    print(f"Attempts: {result.attempts}")


def example_2_generate_and_parse():
    """Example 2: Generate structured output from LLM and parse it."""
    print("\n" + "=" * 60)
    print("Example 2: Generate and Parse from LLM")
    print("=" * 60)

    # Create parser with the UserProfile schema
    parser = JSONParser(
        schema=UserProfile,
        auto_retry=True,
        max_retries=3,
    )

    # Generate structured output from LLM
    result = parser.generate_and_parse(
        prompt="Create a user profile for a software engineer named Alice who is 28 years old and works at a tech startup."
    )

    print(f"Success: {result.success}")
    if result.success:
        print(f"Generated Profile: {result.validated_data}")
    else:
        print(f"Error: {result.error}")
    print(f"Attempts needed: {result.attempts}")


def example_3_xml_parsing():
    """Example 3: XML parsing with schema validation."""
    print("\n" + "=" * 60)
    print("Example 3: XML Parsing")
    print("=" * 60)

    class BookInfo(BaseModel):
        title: str
        author: str
        year: int
        genre: str

    parser = XMLParser(
        schema=BookInfo,
        root_element="book",
        auto_retry=True,
    )

    # Parse XML
    xml_text = """
    <book>
        <title>The Great Gatsby</title>
        <author>F. Scott Fitzgerald</author>
        <year>1925</year>
        <genre>Fiction</genre>
    </book>
    """

    result = parser.parse(xml_text)

    print(f"Success: {result.success}")
    print(f"Parsed Data: {result.data}")


def example_4_markdown_table_parsing():
    """Example 4: Parse markdown tables."""
    print("\n" + "=" * 60)
    print("Example 4: Markdown Table Parsing")
    print("=" * 60)

    class Employee(BaseModel):
        name: str
        department: str
        salary: int

    parser = MarkdownParser(schema=Employee, auto_retry=True)

    # Parse markdown table
    table_text = """
    | name | department | salary |
    |------|------------|--------|
    | Alice | Engineering | 120000 |
    | Bob | Marketing | 95000 |
    | Charlie | Sales | 85000 |
    """

    result = parser.parse(table_text)

    print(f"Success: {result.success}")
    print(f"Rows parsed: {len(result.data) if result.data else 0}")
    if result.validated_data:
        for employee in result.validated_data:
            print(f"  - {employee.name}: {employee.department} (${employee.salary:,})")


def example_5_custom_validation_rules():
    """Example 5: Using custom validation rules."""
    print("\n" + "=" * 60)
    print("Example 5: Custom Validation Rules")
    print("=" * 60)

    # Create validator with custom rules
    validator = SchemaValidator(
        schema=UserProfile,
        custom_rules=[
            email_rule("email"),
            range_rule("age", min_value=18, max_value=100),
        ],
        coerce_types=True,
    )

    # Test valid data
    valid_data = {
        "name": "John Doe",
        "age": 25,
        "email": "john@example.com",
    }

    result = validator.validate(valid_data)
    print(f"Valid data check: is_valid={result.is_valid}")

    # Test invalid data
    invalid_data = {
        "name": "Jane Doe",
        "age": 15,  # Below 18
        "email": "invalid-email",  # Invalid format
    }

    result = validator.validate(invalid_data)
    print(f"Invalid data check: is_valid={result.is_valid}")
    print(f"Errors: {result.errors}")


def example_6_langgraph_retry_handler():
    """Example 6: Using LangGraph-based retry handler."""
    print("\n" + "=" * 60)
    print("Example 6: LangGraph Retry Handler")
    print("=" * 60)

    # Create retry handler with custom config
    config = RetryConfig(
        max_retries=3,
        retry_on_validation_error=True,
        retry_on_parse_error=True,
    )

    handler = RetryHandler(
        schema=ProductInfo,
        config=config,
    )

    # Run the handler
    result = handler.run(
        prompt="Generate product info for a wireless Bluetooth headphone priced at $79.99 with excellent noise cancellation."
    )

    print(f"Success: {result.success}")
    if result.success:
        print(f"Product: {result.validated_data}")
    else:
        print(f"Error: {result.error}")
    print(f"Attempts: {result.attempts}")


def example_7_sentiment_analysis():
    """Example 7: Sentiment analysis with structured output."""
    print("\n" + "=" * 60)
    print("Example 7: Sentiment Analysis")
    print("=" * 60)

    parser = JSONParser(
        schema=SentimentAnalysis,
        auto_retry=True,
    )

    result = parser.generate_and_parse(
        prompt="""Analyze the sentiment of this review:

"The product arrived on time and the packaging was excellent.
However, the battery life is disappointing and the app is buggy.
Overall, it's an okay purchase but could be better."

Provide sentiment analysis with confidence score."""
    )

    print(f"Success: {result.success}")
    if result.success and result.validated_data:
        analysis = result.validated_data
        print(f"Sentiment: {analysis.sentiment}")
        print(f"Confidence: {analysis.confidence}")
        if analysis.summary:
            print(f"Summary: {analysis.summary}")


def example_8_yaml_parsing():
    """Example 8: YAML parsing with custom parser."""
    print("\n" + "=" * 60)
    print("Example 8: YAML Parsing")
    print("=" * 60)

    class ServerConfig(BaseModel):
        host: str
        port: int
        debug: bool
        database: str

    parser = YAMLParser(schema=ServerConfig, auto_retry=True)

    yaml_text = """
    ```yaml
    host: localhost
    port: 8080
    debug: true
    database: postgresql://localhost/mydb
    ```
    """

    result = parser.parse(yaml_text)

    print(f"Success: {result.success}")
    print(f"Config: {result.data}")


def example_9_csv_parsing():
    """Example 9: CSV parsing."""
    print("\n" + "=" * 60)
    print("Example 9: CSV Parsing")
    print("=" * 60)

    class SalesRecord(BaseModel):
        product: str
        quantity: int
        price: float
        date: str

    parser = CSVParser(schema=SalesRecord, auto_retry=True)

    csv_text = """
    product,quantity,price,date
    Widget A,100,29.99,2024-01-15
    Widget B,50,49.99,2024-01-16
    Widget C,75,19.99,2024-01-17
    """

    result = parser.parse(csv_text)

    print(f"Success: {result.success}")
    print(f"Records parsed: {len(result.data) if result.data else 0}")


def example_10_conversational_retry():
    """Example 10: Conversational retry with context."""
    print("\n" + "=" * 60)
    print("Example 10: Conversational Retry Handler")
    print("=" * 60)

    class OrderSummary(BaseModel):
        order_id: str
        items: List[str]
        total: float
        status: str

    handler = ConversationalRetryHandler(
        schema=OrderSummary,
        config=RetryConfig(max_retries=3),
    )

    # First interaction
    context = [
        {"role": "user", "content": "I need to create an order for 3 items."},
        {
            "role": "assistant",
            "content": "I'll help you create an order. What items would you like to add?",
        },
    ]

    result = handler.run_with_context(
        prompt="Add a laptop ($999), mouse ($29), and keyboard ($79). Generate the order summary.",
        context=context,
    )

    print(f"Success: {result.success}")
    if result.success:
        print(f"Order Summary: {result.validated_data}")
    print(f"Conversation turns: {len(result.messages)}")


def example_11_type_coercion():
    """Example 11: Automatic type coercion."""
    print("\n" + "=" * 60)
    print("Example 11: Type Coercion")
    print("=" * 60)

    class Stats(BaseModel):
        count: int
        average: float
        is_valid: bool
        tags: List[str]

    validator = SchemaValidator(schema=Stats, coerce_types=True)

    # Data with string values that need coercion
    data = {
        "count": "42",  # String to int
        "average": "3.14159",  # String to float
        "is_valid": "yes",  # String to bool
        "tags": "python, ai, ml",  # Comma-separated to list
    }

    result = validator.validate(data)

    print(f"Success: {result.is_valid}")
    print(f"Coerced Data: {result.data}")
    if result.validated_model:
        print(f"Validated: count={result.validated_model.count}, tags={result.validated_model.tags}")


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("LLM Output Parser - Usage Examples")
    print("=" * 60)

    # Check for API key
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("\nWARNING: GROQ_API_KEY not set!")
        print("Some examples that require LLM calls will fail.")
        print("Set your API key with: export GROQ_API_KEY=your_key_here\n")

    # Run examples that don't require LLM calls
    try:
        example_1_basic_json_parsing()
        example_3_xml_parsing()
        example_4_markdown_table_parsing()
        example_5_custom_validation_rules()
        example_8_yaml_parsing()
        example_9_csv_parsing()
        example_11_type_coercion()
    except Exception as e:
        print(f"Error in offline examples: {e}")

    # Run examples that require LLM calls
    if api_key:
        print("\n" + "-" * 60)
        print("Running LLM-dependent examples...")
        print("-" * 60)

        try:
            example_2_generate_and_parse()
            example_6_langgraph_retry_handler()
            example_7_sentiment_analysis()
            example_10_conversational_retry()
        except Exception as e:
            print(f"Error in LLM examples: {e}")
    else:
        print("\nSkipping LLM-dependent examples (no API key)")

    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
