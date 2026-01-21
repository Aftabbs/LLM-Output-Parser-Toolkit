"""Retry handler using LangGraph for stateful retry logic and error recovery."""

from typing import Type, TypeVar, Optional, Any, Annotated, Literal
from dataclasses import dataclass, field
from pydantic import BaseModel, ValidationError
import json
import operator

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, BaseMessage
from langchain_core.language_models import BaseChatModel
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from .utils import get_llm, extract_json_from_text, LLMConfig
from .validator import SchemaValidator, ValidationResult

T = TypeVar("T", bound=BaseModel)


@dataclass
class RetryConfig:
    """Configuration for retry behavior."""

    max_retries: int = 3
    retry_on_validation_error: bool = True
    retry_on_parse_error: bool = True
    include_error_in_prompt: bool = True
    escalate_on_failure: bool = False
    temperature_increase_per_retry: float = 0.1


class RetryState(BaseModel):
    """State for the retry graph."""

    messages: Annotated[list[BaseMessage], add_messages] = []
    schema: Optional[dict] = None
    schema_name: str = ""
    original_prompt: str = ""
    current_attempt: int = 0
    max_attempts: int = 3
    last_output: str = ""
    last_error: str = ""
    parsed_data: Optional[dict] = None
    validated_data: Optional[dict] = None
    is_complete: bool = False
    is_success: bool = False


class RetryResult(BaseModel):
    """Result of the retry handler execution."""

    success: bool
    data: Optional[dict] = None
    validated_data: Optional[Any] = None
    error: Optional[str] = None
    attempts: int = 0
    messages: list[dict] = []


class RetryHandler:
    """
    Handles parsing retries using LangGraph for state management.

    Uses a graph-based approach to manage the retry flow:
    1. Generate output from LLM
    2. Parse and validate output
    3. If failed, generate correction prompt and retry
    4. Continue until success or max retries reached
    """

    def __init__(
        self,
        schema: Type[T],
        llm: Optional[BaseChatModel] = None,
        llm_config: Optional[LLMConfig] = None,
        config: Optional[RetryConfig] = None,
        custom_validator: Optional[SchemaValidator] = None,
    ):
        """
        Initialize the retry handler.

        Args:
            schema: Pydantic model class for validation.
            llm: Optional pre-configured LLM instance.
            llm_config: Optional LLM configuration.
            config: Optional retry configuration.
            custom_validator: Optional custom validator with additional rules.
        """
        self.schema = schema
        self.llm = llm or get_llm(llm_config)
        self.config = config or RetryConfig()
        self.validator = custom_validator or SchemaValidator(schema)
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state machine for retry handling."""

        def generate_output(state: RetryState) -> dict:
            """Node: Generate output from LLM."""
            state.current_attempt += 1

            # Build messages for LLM
            messages = []

            # Add system message with schema
            schema_json = json.dumps(state.schema, indent=2)
            system_content = f"""You are a helpful assistant that outputs structured JSON data.
Always respond with valid JSON that matches this schema:
{schema_json}

Output ONLY valid JSON, no explanations or markdown code blocks."""

            messages.append(SystemMessage(content=system_content))

            # Add the conversation history
            messages.extend(state.messages)

            # If this is a retry, add correction context
            if state.current_attempt > 1 and state.last_error:
                correction = f"""Your previous output was invalid.

Previous output:
{state.last_output}

Error:
{state.last_error}

Please provide a corrected JSON response that matches the schema exactly."""
                messages.append(HumanMessage(content=correction))

            # Generate response
            response = self.llm.invoke(messages)
            output = response.content

            # Update state
            new_messages = list(state.messages)
            if state.current_attempt == 1:
                new_messages.append(HumanMessage(content=state.original_prompt))
            new_messages.append(AIMessage(content=output))

            return {
                "messages": new_messages,
                "last_output": output,
                "current_attempt": state.current_attempt,
            }

        def parse_and_validate(state: RetryState) -> dict:
            """Node: Parse output and validate against schema."""
            output = state.last_output

            # Try to extract JSON
            json_data = extract_json_from_text(output)

            if json_data is None:
                return {
                    "last_error": "Could not extract valid JSON from output",
                    "parsed_data": None,
                }

            # Validate against schema
            validation_result = self.validator.validate(json_data)

            if validation_result.is_valid:
                return {
                    "parsed_data": json_data,
                    "validated_data": (
                        validation_result.validated_model.model_dump()
                        if validation_result.validated_model
                        else json_data
                    ),
                    "last_error": "",
                    "is_complete": True,
                    "is_success": True,
                }
            else:
                errors = "; ".join(validation_result.errors)
                return {
                    "parsed_data": json_data,
                    "last_error": errors,
                }

        def should_retry(state: RetryState) -> Literal["generate", "end"]:
            """Edge: Determine if we should retry or end."""
            if state.is_success:
                return "end"

            if state.current_attempt >= state.max_attempts:
                return "end"

            if state.last_error:
                if "JSON" in state.last_error and self.config.retry_on_parse_error:
                    return "generate"
                if self.config.retry_on_validation_error:
                    return "generate"

            return "end"

        # Build the graph
        workflow = StateGraph(RetryState)

        # Add nodes
        workflow.add_node("generate", generate_output)
        workflow.add_node("validate", parse_and_validate)

        # Add edges
        workflow.add_edge("generate", "validate")
        workflow.add_conditional_edges(
            "validate",
            should_retry,
            {
                "generate": "generate",
                "end": END,
            },
        )

        # Set entry point
        workflow.set_entry_point("generate")

        return workflow.compile()

    def run(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> RetryResult:
        """
        Run the retry handler for a given prompt.

        Args:
            prompt: User prompt for the LLM.
            system_prompt: Optional additional system context.

        Returns:
            RetryResult with success status and data.
        """
        # Initialize state
        initial_state = RetryState(
            messages=[],
            schema=self.schema.model_json_schema(),
            schema_name=self.schema.__name__,
            original_prompt=prompt,
            current_attempt=0,
            max_attempts=self.config.max_retries,
        )

        # Run the graph
        final_state = self.graph.invoke(initial_state)

        # Convert messages to serializable format
        messages = []
        for msg in final_state.get("messages", []):
            msg_dict = {"role": type(msg).__name__, "content": msg.content}
            messages.append(msg_dict)

        return RetryResult(
            success=final_state.get("is_success", False),
            data=final_state.get("parsed_data"),
            validated_data=final_state.get("validated_data"),
            error=final_state.get("last_error") or None,
            attempts=final_state.get("current_attempt", 0),
            messages=messages,
        )

    async def arun(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> RetryResult:
        """
        Async version of run.

        Args:
            prompt: User prompt for the LLM.
            system_prompt: Optional additional system context.

        Returns:
            RetryResult with success status and data.
        """
        # Initialize state
        initial_state = RetryState(
            messages=[],
            schema=self.schema.model_json_schema(),
            schema_name=self.schema.__name__,
            original_prompt=prompt,
            current_attempt=0,
            max_attempts=self.config.max_retries,
        )

        # Run the graph asynchronously
        final_state = await self.graph.ainvoke(initial_state)

        # Convert messages to serializable format
        messages = []
        for msg in final_state.get("messages", []):
            msg_dict = {"role": type(msg).__name__, "content": msg.content}
            messages.append(msg_dict)

        return RetryResult(
            success=final_state.get("is_success", False),
            data=final_state.get("parsed_data"),
            validated_data=final_state.get("validated_data"),
            error=final_state.get("last_error") or None,
            attempts=final_state.get("current_attempt", 0),
            messages=messages,
        )


class ConversationalRetryHandler(RetryHandler):
    """
    Extended retry handler that maintains conversation context.

    Useful for multi-turn interactions where previous context
    should inform retry attempts.
    """

    def __init__(
        self,
        schema: Type[T],
        llm: Optional[BaseChatModel] = None,
        llm_config: Optional[LLMConfig] = None,
        config: Optional[RetryConfig] = None,
        custom_validator: Optional[SchemaValidator] = None,
    ):
        super().__init__(schema, llm, llm_config, config, custom_validator)
        self.conversation_history: list[BaseMessage] = []

    def run_with_context(
        self,
        prompt: str,
        context: Optional[list[dict]] = None,
    ) -> RetryResult:
        """
        Run with additional context from previous interactions.

        Args:
            prompt: User prompt for the LLM.
            context: Optional list of previous messages.

        Returns:
            RetryResult with success status and data.
        """
        # Build initial messages from context
        initial_messages = []
        if context:
            for msg in context:
                role = msg.get("role", "").lower()
                content = msg.get("content", "")
                if "human" in role or "user" in role:
                    initial_messages.append(HumanMessage(content=content))
                elif "ai" in role or "assistant" in role:
                    initial_messages.append(AIMessage(content=content))
                elif "system" in role:
                    initial_messages.append(SystemMessage(content=content))

        # Initialize state with context
        initial_state = RetryState(
            messages=initial_messages,
            schema=self.schema.model_json_schema(),
            schema_name=self.schema.__name__,
            original_prompt=prompt,
            current_attempt=0,
            max_attempts=self.config.max_retries,
        )

        # Run the graph
        final_state = self.graph.invoke(initial_state)

        # Update conversation history
        self.conversation_history = final_state.get("messages", [])

        # Convert messages to serializable format
        messages = []
        for msg in self.conversation_history:
            msg_dict = {"role": type(msg).__name__, "content": msg.content}
            messages.append(msg_dict)

        return RetryResult(
            success=final_state.get("is_success", False),
            data=final_state.get("parsed_data"),
            validated_data=final_state.get("validated_data"),
            error=final_state.get("last_error") or None,
            attempts=final_state.get("current_attempt", 0),
            messages=messages,
        )

    def get_conversation_history(self) -> list[dict]:
        """Get the current conversation history."""
        return [
            {"role": type(msg).__name__, "content": msg.content}
            for msg in self.conversation_history
        ]

    def clear_history(self):
        """Clear the conversation history."""
        self.conversation_history = []


class StreamingRetryHandler:
    """
    Handles streaming LLM outputs with retry capability.

    Accumulates streamed tokens and validates once complete.
    """

    def __init__(
        self,
        schema: Type[T],
        llm: Optional[BaseChatModel] = None,
        llm_config: Optional[LLMConfig] = None,
        config: Optional[RetryConfig] = None,
    ):
        self.schema = schema
        self.llm = llm or get_llm(llm_config)
        self.config = config or RetryConfig()
        self.validator = SchemaValidator(schema)

    def stream(
        self,
        prompt: str,
        on_token: Optional[callable] = None,
    ) -> RetryResult:
        """
        Stream LLM output and validate once complete.

        Args:
            prompt: User prompt.
            on_token: Optional callback for each token.

        Returns:
            RetryResult with validated data.
        """
        schema_json = json.dumps(self.schema.model_json_schema(), indent=2)
        system_content = f"""You are a helpful assistant that outputs structured JSON data.
Always respond with valid JSON that matches this schema:
{schema_json}

Output ONLY valid JSON, no explanations."""

        messages = [
            SystemMessage(content=system_content),
            HumanMessage(content=prompt),
        ]

        for attempt in range(1, self.config.max_retries + 1):
            accumulated = ""

            # Stream the response
            for chunk in self.llm.stream(messages):
                token = chunk.content
                accumulated += token
                if on_token:
                    on_token(token)

            # Validate accumulated output
            json_data = extract_json_from_text(accumulated)

            if json_data:
                result = self.validator.validate(json_data)
                if result.is_valid:
                    return RetryResult(
                        success=True,
                        data=json_data,
                        validated_data=(
                            result.validated_model.model_dump()
                            if result.validated_model
                            else json_data
                        ),
                        attempts=attempt,
                    )

                # Prepare for retry
                if attempt < self.config.max_retries:
                    error_msg = "; ".join(result.errors)
                    messages.append(AIMessage(content=accumulated))
                    messages.append(
                        HumanMessage(
                            content=f"Invalid output. Error: {error_msg}. Please fix and output valid JSON."
                        )
                    )
            else:
                if attempt < self.config.max_retries:
                    messages.append(AIMessage(content=accumulated))
                    messages.append(
                        HumanMessage(
                            content="Could not parse JSON. Please output valid JSON only."
                        )
                    )

        return RetryResult(
            success=False,
            error="Max retries exceeded",
            attempts=self.config.max_retries,
        )
