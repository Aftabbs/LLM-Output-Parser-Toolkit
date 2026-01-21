"""Schema validation module with Pydantic integration and custom rules."""

from typing import Type, TypeVar, Optional, Any, List, Callable, Dict, Union
from dataclasses import dataclass, field
from pydantic import BaseModel, ValidationError
import json

T = TypeVar("T", bound=BaseModel)


@dataclass
class ValidationResult:
    """Result of a validation operation."""

    is_valid: bool
    data: Optional[Any] = None
    validated_model: Optional[Any] = None
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert result to dictionary."""
        return {
            "is_valid": self.is_valid,
            "data": self.data,
            "errors": self.errors,
            "warnings": self.warnings,
        }


class ValidationRule:
    """Custom validation rule that can be applied to data."""

    def __init__(
        self,
        name: str,
        validator: Callable[[Any], bool],
        error_message: str,
        field_path: Optional[str] = None,
        is_warning: bool = False,
    ):
        """
        Initialize a validation rule.

        Args:
            name: Name of the rule for identification.
            validator: Function that returns True if validation passes.
            error_message: Message to display if validation fails.
            field_path: Optional dot-notation path to specific field (e.g., "user.email").
            is_warning: If True, produces warning instead of error.
        """
        self.name = name
        self.validator = validator
        self.error_message = error_message
        self.field_path = field_path
        self.is_warning = is_warning

    def validate(self, data: Any) -> tuple[bool, Optional[str]]:
        """
        Run the validation rule.

        Args:
            data: Data to validate.

        Returns:
            Tuple of (is_valid, error_message or None).
        """
        # Extract field value if field_path is specified
        if self.field_path:
            value = self._get_nested_value(data, self.field_path)
            if value is None:
                return True, None  # Skip if field doesn't exist
        else:
            value = data

        try:
            if self.validator(value):
                return True, None
            return False, self.error_message
        except Exception as e:
            return False, f"{self.error_message} (validation error: {str(e)})"

    def _get_nested_value(self, data: Any, path: str) -> Any:
        """Get a nested value from data using dot notation."""
        parts = path.split(".")
        current = data

        for part in parts:
            if isinstance(current, dict):
                current = current.get(part)
            elif hasattr(current, part):
                current = getattr(current, part)
            else:
                return None

            if current is None:
                return None

        return current


class SchemaValidator:
    """
    Validates data against Pydantic schemas with support for custom rules.

    Provides comprehensive validation with detailed error reporting
    and optional type coercion.
    """

    def __init__(
        self,
        schema: Type[T],
        custom_rules: Optional[List[ValidationRule]] = None,
        coerce_types: bool = True,
        strict: bool = False,
    ):
        """
        Initialize the validator.

        Args:
            schema: Pydantic model class for validation.
            custom_rules: Optional list of custom validation rules.
            coerce_types: Whether to attempt type coercion before validation.
            strict: If True, extra fields cause validation failure.
        """
        self.schema = schema
        self.custom_rules = custom_rules or []
        self.coerce_types = coerce_types
        self.strict = strict

    def validate(self, data: Any) -> ValidationResult:
        """
        Validate data against schema and custom rules.

        Args:
            data: Data to validate (dict, JSON string, or Pydantic model).

        Returns:
            ValidationResult with validation status and any errors.
        """
        errors = []
        warnings = []

        # Convert string to dict if needed
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError as e:
                return ValidationResult(
                    is_valid=False,
                    errors=[f"Invalid JSON: {str(e)}"],
                )

        # Convert Pydantic model to dict
        if isinstance(data, BaseModel):
            data = data.model_dump()

        # Apply type coercion if enabled
        if self.coerce_types:
            data = self._coerce_data(data)

        # Check for extra fields in strict mode
        if self.strict and isinstance(data, dict):
            schema_fields = set(self.schema.model_fields.keys())
            data_fields = set(data.keys())
            extra_fields = data_fields - schema_fields

            if extra_fields:
                errors.append(f"Extra fields not allowed: {', '.join(extra_fields)}")
                return ValidationResult(is_valid=False, data=data, errors=errors)

        # Validate against Pydantic schema
        validated_model = None
        try:
            validated_model = self.schema.model_validate(data)
        except ValidationError as e:
            for error in e.errors():
                loc = ".".join(str(x) for x in error["loc"])
                msg = error["msg"]
                errors.append(f"{loc}: {msg}")

        # Apply custom rules
        for rule in self.custom_rules:
            is_valid, error_msg = rule.validate(data)
            if not is_valid and error_msg:
                if rule.is_warning:
                    warnings.append(f"[{rule.name}] {error_msg}")
                else:
                    errors.append(f"[{rule.name}] {error_msg}")

        return ValidationResult(
            is_valid=len(errors) == 0,
            data=data,
            validated_model=validated_model,
            errors=errors,
            warnings=warnings,
        )

    def _coerce_data(self, data: Any) -> Any:
        """
        Attempt to coerce data types to match schema expectations.

        Args:
            data: Data to coerce.

        Returns:
            Coerced data.
        """
        if not isinstance(data, dict):
            return data

        coerced = {}
        for field_name, field_info in self.schema.model_fields.items():
            if field_name not in data:
                continue

            value = data[field_name]
            target_type = field_info.annotation
            coerced[field_name] = self._coerce_value(value, target_type)

        # Include any extra fields as-is
        for key, value in data.items():
            if key not in coerced:
                coerced[key] = value

        return coerced

    def _coerce_value(self, value: Any, target_type: Any) -> Any:
        """Attempt to coerce a single value to target type."""
        if value is None:
            return None

        # Get the actual type from Optional, Union, etc.
        origin = getattr(target_type, "__origin__", None)
        if origin is Union:
            args = getattr(target_type, "__args__", ())
            # Try each type in the Union
            for arg in args:
                if arg is type(None):
                    continue
                try:
                    return self._coerce_value(value, arg)
                except (ValueError, TypeError):
                    continue
            return value

        # Handle basic types
        type_name = str(target_type).lower()

        if "str" in type_name:
            return str(value)

        if "int" in type_name:
            if isinstance(value, str):
                # Handle strings like "25 years old"
                import re

                match = re.search(r"-?\d+", value)
                if match:
                    return int(match.group())
            return int(value)

        if "float" in type_name:
            if isinstance(value, str):
                import re

                match = re.search(r"-?\d+\.?\d*", value)
                if match:
                    return float(match.group())
            return float(value)

        if "bool" in type_name:
            if isinstance(value, str):
                return value.lower() in ("true", "yes", "1", "on")
            return bool(value)

        if "list" in type_name:
            if isinstance(value, str):
                try:
                    parsed = json.loads(value)
                    if isinstance(parsed, list):
                        return parsed
                except json.JSONDecodeError:
                    return [v.strip() for v in value.split(",")]
            return list(value) if hasattr(value, "__iter__") else [value]

        return value

    def add_rule(self, rule: ValidationRule) -> "SchemaValidator":
        """
        Add a custom validation rule.

        Args:
            rule: ValidationRule to add.

        Returns:
            Self for chaining.
        """
        self.custom_rules.append(rule)
        return self

    def remove_rule(self, rule_name: str) -> "SchemaValidator":
        """
        Remove a custom validation rule by name.

        Args:
            rule_name: Name of the rule to remove.

        Returns:
            Self for chaining.
        """
        self.custom_rules = [r for r in self.custom_rules if r.name != rule_name]
        return self

    @classmethod
    def from_json_schema(cls, json_schema: dict) -> "SchemaValidator":
        """
        Create a validator from a JSON schema.

        Args:
            json_schema: JSON schema dictionary.

        Returns:
            SchemaValidator instance.
        """
        from pydantic import create_model

        # Convert JSON schema to Pydantic model
        fields = {}
        properties = json_schema.get("properties", {})
        required = json_schema.get("required", [])

        type_mapping = {
            "string": str,
            "integer": int,
            "number": float,
            "boolean": bool,
            "array": list,
            "object": dict,
        }

        for prop_name, prop_schema in properties.items():
            json_type = prop_schema.get("type", "string")
            python_type = type_mapping.get(json_type, Any)

            if prop_name in required:
                fields[prop_name] = (python_type, ...)
            else:
                fields[prop_name] = (Optional[python_type], None)

        DynamicModel = create_model("DynamicSchema", **fields)
        return cls(DynamicModel)


# Pre-built validation rules for common use cases
def email_rule(field_path: str = "email") -> ValidationRule:
    """Create a rule that validates email format."""
    import re

    pattern = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
    return ValidationRule(
        name="email_format",
        validator=lambda x: bool(re.match(pattern, str(x))),
        error_message="Invalid email format",
        field_path=field_path,
    )


def url_rule(field_path: str = "url") -> ValidationRule:
    """Create a rule that validates URL format."""
    import re

    pattern = r"^https?://[^\s/$.?#].[^\s]*$"
    return ValidationRule(
        name="url_format",
        validator=lambda x: bool(re.match(pattern, str(x))),
        error_message="Invalid URL format",
        field_path=field_path,
    )


def range_rule(
    field_path: str,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> ValidationRule:
    """Create a rule that validates numeric range."""

    def validator(x):
        try:
            val = float(x)
            if min_value is not None and val < min_value:
                return False
            if max_value is not None and val > max_value:
                return False
            return True
        except (ValueError, TypeError):
            return False

    range_str = ""
    if min_value is not None and max_value is not None:
        range_str = f"between {min_value} and {max_value}"
    elif min_value is not None:
        range_str = f">= {min_value}"
    elif max_value is not None:
        range_str = f"<= {max_value}"

    return ValidationRule(
        name=f"range_{field_path}",
        validator=validator,
        error_message=f"Value must be {range_str}",
        field_path=field_path,
    )


def length_rule(
    field_path: str,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
) -> ValidationRule:
    """Create a rule that validates string length."""

    def validator(x):
        try:
            length = len(str(x))
            if min_length is not None and length < min_length:
                return False
            if max_length is not None and length > max_length:
                return False
            return True
        except TypeError:
            return False

    range_str = ""
    if min_length is not None and max_length is not None:
        range_str = f"between {min_length} and {max_length} characters"
    elif min_length is not None:
        range_str = f"at least {min_length} characters"
    elif max_length is not None:
        range_str = f"at most {max_length} characters"

    return ValidationRule(
        name=f"length_{field_path}",
        validator=validator,
        error_message=f"Length must be {range_str}",
        field_path=field_path,
    )


def required_rule(field_path: str) -> ValidationRule:
    """Create a rule that ensures a field is present and not empty."""
    return ValidationRule(
        name=f"required_{field_path}",
        validator=lambda x: x is not None and str(x).strip() != "",
        error_message=f"Field is required",
        field_path=field_path,
    )


def pattern_rule(field_path: str, pattern: str, description: str = "") -> ValidationRule:
    """Create a rule that validates against a regex pattern."""
    import re

    return ValidationRule(
        name=f"pattern_{field_path}",
        validator=lambda x: bool(re.match(pattern, str(x))),
        error_message=f"Value does not match required pattern{': ' + description if description else ''}",
        field_path=field_path,
    )
