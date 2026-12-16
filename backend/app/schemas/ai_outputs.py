"""Pydantic contracts for structured LLM outputs.

Each model is (1) turned into a strict JSON schema that constrains the LLM's
output, and (2) used to validate the response before it reaches the client.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class EntityGroups(BaseModel):
    people: list[str] = Field(default_factory=list)
    organizations: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    dates: list[str] = Field(default_factory=list)
    monetary_values: list[str] = Field(default_factory=list)
    percentages: list[str] = Field(default_factory=list)
    emails: list[str] = Field(default_factory=list)
    phone_numbers: list[str] = Field(default_factory=list)
    urls: list[str] = Field(default_factory=list)


class DatedEvent(BaseModel):
    date: str
    description: str


class EntityExtraction(BaseModel):
    summary: str
    entities: EntityGroups
    topics: list[str]
    key_points: list[str]
    important_dates: list[DatedEvent]


class DocumentAnalysis(BaseModel):
    title: str
    document_type: str
    summary: str
    key_points: list[str]
    topics: list[str]
    entities: EntityGroups
    important_dates: list[DatedEvent]
    action_items: list[str]
    risks: list[str]
    sentiment: Literal["positive", "neutral", "negative", "mixed"]


class DocumentAnswer(BaseModel):
    answer: str
    supporting_quotes: list[str]
    confidence: Literal["high", "medium", "low"]
    answerable: bool


class StructuredSummary(BaseModel):
    title: str
    tldr: str
    key_points: list[str]
    decisions: list[str]
    action_items: list[str]
    open_questions: list[str]


class Classification(BaseModel):
    category: str
    confidence: float
    sentiment: Literal["positive", "neutral", "negative", "mixed"]
    urgency: Literal["low", "medium", "high"]
    rationale: str


class Insight(BaseModel):
    title: str
    detail: str


class DatasetInsights(BaseModel):
    headline: str
    insights: list[Insight]
    recommendations: list[str]
