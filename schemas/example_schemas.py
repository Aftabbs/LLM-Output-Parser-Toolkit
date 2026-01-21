"""Common schema templates using Pydantic for LLM output parsing."""

from typing import Optional, List, Literal
from pydantic import BaseModel, Field, EmailStr
from datetime import datetime


# User and Contact Schemas
class UserProfile(BaseModel):
    """Schema for user profile information."""

    name: str = Field(description="Full name of the user")
    age: int = Field(ge=0, le=150, description="Age in years")
    email: str = Field(description="Email address")
    occupation: Optional[str] = Field(default=None, description="Current occupation")
    bio: Optional[str] = Field(default=None, description="Short biography")


class ContactInfo(BaseModel):
    """Schema for contact information extraction."""

    name: str = Field(description="Person or company name")
    email: Optional[str] = Field(default=None, description="Email address")
    phone: Optional[str] = Field(default=None, description="Phone number")
    address: Optional[str] = Field(default=None, description="Physical address")
    website: Optional[str] = Field(default=None, description="Website URL")


# Product and E-commerce Schemas
class ProductInfo(BaseModel):
    """Schema for product information."""

    name: str = Field(description="Product name")
    description: str = Field(description="Product description")
    price: float = Field(ge=0, description="Price in dollars")
    currency: str = Field(default="USD", description="Currency code")
    category: Optional[str] = Field(default=None, description="Product category")
    in_stock: bool = Field(default=True, description="Whether the product is in stock")
    rating: Optional[float] = Field(
        default=None, ge=0, le=5, description="Average rating out of 5"
    )


# Task Management Schemas
class TaskItem(BaseModel):
    """Schema for a single task item."""

    title: str = Field(description="Task title")
    description: Optional[str] = Field(default=None, description="Detailed description")
    priority: Literal["low", "medium", "high"] = Field(
        default="medium", description="Task priority level"
    )
    status: Literal["pending", "in_progress", "completed"] = Field(
        default="pending", description="Current status"
    )
    due_date: Optional[str] = Field(default=None, description="Due date (YYYY-MM-DD)")
    assignee: Optional[str] = Field(default=None, description="Person assigned to task")


class TaskList(BaseModel):
    """Schema for a list of tasks."""

    title: str = Field(description="Task list title")
    tasks: List[TaskItem] = Field(description="List of tasks")
    total_count: int = Field(description="Total number of tasks")


# NLP Analysis Schemas
class SentimentAnalysis(BaseModel):
    """Schema for sentiment analysis results."""

    text: str = Field(description="The analyzed text")
    sentiment: Literal["positive", "negative", "neutral", "mixed"] = Field(
        description="Overall sentiment"
    )
    confidence: float = Field(ge=0, le=1, description="Confidence score (0-1)")
    aspects: Optional[List[dict]] = Field(
        default=None, description="Aspect-based sentiments"
    )
    summary: Optional[str] = Field(
        default=None, description="Brief summary of sentiment analysis"
    )


class Entity(BaseModel):
    """Schema for a single extracted entity."""

    text: str = Field(description="The entity text")
    type: str = Field(description="Entity type (PERSON, ORG, LOCATION, etc.)")
    confidence: Optional[float] = Field(
        default=None, ge=0, le=1, description="Confidence score"
    )


class EntityExtraction(BaseModel):
    """Schema for named entity extraction results."""

    text: str = Field(description="The analyzed text")
    entities: List[Entity] = Field(description="Extracted entities")
    entity_count: int = Field(description="Total number of entities found")


# Q&A and Knowledge Schemas
class QuestionAnswer(BaseModel):
    """Schema for question answering results."""

    question: str = Field(description="The original question")
    answer: str = Field(description="The generated answer")
    confidence: Optional[float] = Field(
        default=None, ge=0, le=1, description="Confidence in the answer"
    )
    sources: Optional[List[str]] = Field(
        default=None, description="Source references"
    )
    related_questions: Optional[List[str]] = Field(
        default=None, description="Related follow-up questions"
    )


class CodeExplanation(BaseModel):
    """Schema for code explanation results."""

    code: str = Field(description="The code being explained")
    language: str = Field(description="Programming language")
    explanation: str = Field(description="Plain language explanation")
    complexity: Optional[Literal["simple", "moderate", "complex"]] = Field(
        default=None, description="Code complexity level"
    )
    key_concepts: Optional[List[str]] = Field(
        default=None, description="Key programming concepts used"
    )
    suggestions: Optional[List[str]] = Field(
        default=None, description="Improvement suggestions"
    )


# Summarization Schemas
class SummaryResult(BaseModel):
    """Schema for text summarization results."""

    original_text: Optional[str] = Field(
        default=None, description="Original text (truncated if long)"
    )
    summary: str = Field(description="Generated summary")
    key_points: List[str] = Field(description="Main key points")
    word_count_original: Optional[int] = Field(
        default=None, description="Original word count"
    )
    word_count_summary: Optional[int] = Field(
        default=None, description="Summary word count"
    )


# Classification Schemas
class ClassificationResult(BaseModel):
    """Schema for text classification results."""

    text: str = Field(description="The classified text")
    category: str = Field(description="Assigned category")
    confidence: float = Field(ge=0, le=1, description="Classification confidence")
    all_categories: Optional[List[dict]] = Field(
        default=None, description="All categories with scores"
    )
    reasoning: Optional[str] = Field(
        default=None, description="Reasoning for classification"
    )


# Data Extraction Schemas
class DataExtractionResult(BaseModel):
    """Schema for structured data extraction from unstructured text."""

    source_text: Optional[str] = Field(
        default=None, description="Source text (truncated)"
    )
    extracted_data: dict = Field(description="Extracted structured data")
    fields_found: List[str] = Field(description="List of fields successfully extracted")
    fields_missing: Optional[List[str]] = Field(
        default=None, description="Fields that could not be extracted"
    )
    extraction_confidence: float = Field(
        ge=0, le=1, description="Overall extraction confidence"
    )


# Form Filling Schemas
class FormField(BaseModel):
    """Schema for a single form field."""

    field_name: str = Field(description="Name of the form field")
    value: str = Field(description="Value to fill in")
    field_type: Optional[str] = Field(
        default=None, description="Type of field (text, email, phone, etc.)"
    )
    confidence: Optional[float] = Field(
        default=None, ge=0, le=1, description="Confidence in the value"
    )


class FormFillingResult(BaseModel):
    """Schema for form auto-filling results."""

    form_name: Optional[str] = Field(default=None, description="Name of the form")
    fields: List[FormField] = Field(description="Form fields with values")
    complete: bool = Field(description="Whether all required fields are filled")
    missing_required: Optional[List[str]] = Field(
        default=None, description="Missing required fields"
    )


# API Response Schemas
class APIResponse(BaseModel):
    """Schema for structured API-like responses."""

    status: Literal["success", "error", "partial"] = Field(description="Response status")
    message: str = Field(description="Human-readable message")
    data: Optional[dict] = Field(default=None, description="Response data")
    errors: Optional[List[str]] = Field(default=None, description="Error messages")
    metadata: Optional[dict] = Field(default=None, description="Additional metadata")


# Comparison Schemas
class ComparisonItem(BaseModel):
    """Schema for an item being compared."""

    name: str = Field(description="Item name")
    pros: List[str] = Field(description="Advantages")
    cons: List[str] = Field(description="Disadvantages")
    score: Optional[float] = Field(
        default=None, ge=0, le=10, description="Overall score out of 10"
    )


class ComparisonResult(BaseModel):
    """Schema for comparison analysis results."""

    items: List[ComparisonItem] = Field(description="Items being compared")
    recommendation: str = Field(description="Recommended choice")
    reasoning: str = Field(description="Reasoning for recommendation")
    comparison_criteria: List[str] = Field(description="Criteria used for comparison")
