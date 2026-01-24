# LLM Output Parser Toolkit

A robust toolkit for parsing and validating structured outputs from Large Language Models, with automatic retry and error correction. Built with **LangChain**, **LangGraph**, and **Groq API**. 
   
## Features   
   
- **Multiple Output Formats**: JSON, XML, YAML, CSV, Markdown tables  
- **Schema Validation**: Pydantic-based validation with custom rules   
- **Auto-Retry Logic**: LangGraph-powered state machine for intelligent retries 
- **Error Recovery**: Automatic correction prompts for malformed outputs
- **Type Coercion**: Automatic type conversion and normalization
- **Streaming Support**: Parse outputs as they're generated
- **Custom Parsers**: Extensible base class for custom formats

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/llm-output-parser.git
cd llm-output-parser

# Install dependencies
pip install -r requirements.txt

# Set up your Groq API key
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

## Quick Start

### 1. Basic JSON Parsing

```python
from src.parsers.json_parser import JSONParser
from pydantic import BaseModel

class UserProfile(BaseModel):
    name: str
    age: int
    email: str

# Create parser with auto-retry
parser = JSONParser(schema=UserProfile, auto_retry=True)

# Parse LLM output (handles markdown code blocks, extra text, etc.)
llm_output = '''
Here's the user profile:
```json
{"name": "Alice", "age": 28, "email": "alice@example.com"}
```
'''
result = parser.parse(llm_output)

if result.success:
    user = result.validated_data
    print(f"Name: {user.name}, Age: {user.age}")
```

### 2. Generate Structured Output from LLM

```python
from src.parsers.json_parser import JSONParser
from schemas.example_schemas import ProductInfo

parser = JSONParser(schema=ProductInfo, auto_retry=True)

# Generate and parse in one call
result = parser.generate_and_parse(
    prompt="Create product info for wireless Bluetooth headphones priced at $79.99"
)

if result.success:
    product = result.validated_data
    print(f"Product: {product.name} - ${product.price}")
```

### 3. LangGraph Retry Handler

```python
from src.retry_handler import RetryHandler, RetryConfig
from schemas.example_schemas import SentimentAnalysis

# Configure retry behavior
config = RetryConfig(
    max_retries=3,
    retry_on_validation_error=True,
    retry_on_parse_error=True,
)

handler = RetryHandler(schema=SentimentAnalysis, config=config)

result = handler.run(
    prompt="Analyze sentiment: 'Great product but shipping was slow'"
)

print(f"Sentiment: {result.validated_data['sentiment']}")
print(f"Attempts needed: {result.attempts}")
```

### 4. Custom Validation Rules

```python
from src.validator import SchemaValidator, email_rule, range_rule
from pydantic import BaseModel

class User(BaseModel):
    name: str
    age: int
    email: str

validator = SchemaValidator(
    schema=User,
    custom_rules=[
        email_rule("email"),
        range_rule("age", min_value=18, max_value=100),
    ],
    coerce_types=True,  # Automatically convert "30" to 30
)

result = validator.validate({
    "name": "Alice",
    "age": "25",  # Will be coerced to int
    "email": "alice@example.com"
})

print(f"Valid: {result.is_valid}")
```

### 5. XML Parsing

```python
from src.parsers.xml_parser import XMLParser
from pydantic import BaseModel

class Book(BaseModel):
    title: str
    author: str
    year: int

parser = XMLParser(schema=Book, root_element="book")

xml_output = """
<book>
    <title>The Great Gatsby</title>
    <author>F. Scott Fitzgerald</author>
    <year>1925</year>
</book>
"""

result = parser.parse(xml_output)
```

### 6. Markdown Table Parsing

```python
from src.parsers.markdown_parser import MarkdownParser
from pydantic import BaseModel

class Employee(BaseModel):
    name: str
    department: str
    salary: int

parser = MarkdownParser(schema=Employee)

table = """
| name | department | salary |
|------|------------|--------|
| Alice | Engineering | 120000 |
| Bob | Marketing | 95000 |
"""

result = parser.parse(table)
# Returns list of validated Employee objects
```

## Project Structure

```
llm-output-parser/
├── src/
│   ├── __init__.py
│   ├── utils.py                # LLM config, extraction helpers
│   ├── validator.py            # Schema validation with custom rules
│   ├── retry_handler.py        # LangGraph-based retry logic
│   └── parsers/
│       ├── __init__.py
│       ├── json_parser.py      # JSON extraction and validation
│       ├── xml_parser.py       # XML parsing with xmltodict
│       ├── markdown_parser.py  # Markdown table parsing
│       └── custom_parser.py    # Base class + YAML/CSV parsers
├── schemas/
│   ├── __init__.py
│   └── example_schemas.py      # Common Pydantic schemas
├── examples/
│   ├── __init__.py
│   └── parse_llm_response.py   # Comprehensive usage examples
├── tests/
│   ├── __init__.py
│   └── test_parsers.py         # Unit tests
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Configuration

### LLM Configuration

```python
from src.utils import LLMConfig, get_llm

# Use defaults (reads GROQ_API_KEY from environment)
llm = get_llm()

# Or configure explicitly
config = LLMConfig(
    api_key="your-api-key",
    model="openai/gpt-oss-120b",
    temperature=0.0,
    max_tokens=4096,
    max_retries=3,
)
llm = get_llm(config)
```

### Retry Configuration

```python
from src.retry_handler import RetryConfig

config = RetryConfig(
    max_retries=3,                    # Max retry attempts
    retry_on_validation_error=True,   # Retry on schema validation failures
    retry_on_parse_error=True,        # Retry on JSON/XML parse failures
    include_error_in_prompt=True,     # Include error details in correction prompt
    escalate_on_failure=False,        # Future: escalate to human/other model
)
```

## Available Schemas

The `schemas/example_schemas.py` module includes ready-to-use schemas:

- `UserProfile` - User information
- `ProductInfo` - E-commerce products
- `ContactInfo` - Contact details
- `TaskItem`, `TaskList` - Task management
- `SentimentAnalysis` - Sentiment analysis results
- `EntityExtraction` - Named entity extraction
- `QuestionAnswer` - Q&A format
- `CodeExplanation` - Code documentation
- `SummaryResult` - Text summarization
- `ClassificationResult` - Text classification
- `DataExtractionResult` - Structured data extraction

## Built-in Validation Rules

```python
from src.validator import (
    email_rule,      # Validate email format
    url_rule,        # Validate URL format
    range_rule,      # Validate numeric range
    length_rule,     # Validate string length
    required_rule,   # Ensure field is present
    pattern_rule,    # Match regex pattern
)
```

## Running Examples

```bash
# Set your API key
export GROQ_API_KEY=your_key_here

# Run all examples
python examples/parse_llm_response.py
```

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_parsers.py -v
```

## Technology Stack

- **LangChain** - LLM orchestration and structured output
- **LangGraph** - State machine for retry logic
- **Groq API** - Fast LLM inference
- **Pydantic** - Schema validation
- **xmltodict** - XML parsing
- **PyYAML** - YAML support

## Use Cases

- Extract structured data from LLM responses
- Validate LLM outputs against schemas
- Build reliable LLM-powered APIs
- Create form-filling agents
- Parse complex multi-field responses
- Implement retry logic for unreliable outputs

## Why This Matters

LLMs are powerful but unpredictable. Getting structured, validated outputs is crucial for production systems. This toolkit handles the messy reality of LLM outputs so you can focus on building features.

## License

MIT License
