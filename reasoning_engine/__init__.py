"""
Real-Time Reasoning Engine

A production-grade system for transparent, auditable AI reasoning.
Decomposes complex questions into DAGs, gathers evidence, reasons step-by-step
with confidence scoring, quantifies uncertainty, and synthesizes answers
with inline citations and full audit trails.
"""

__version__ = "0.1.0"

from reasoning_engine.models import (
    ConfidenceBadge,
    ConfidenceLevel,
    Evidence,
    EvidencePackage,
    ReasoningDAG,
    ReasoningStep,
    ReasoningTrace,
    SearchResult,
    SubQuestion,
    SubQuestionType,
    SynthesizedAnswer,
    UncertaintyAnalysis,
    UncertaintyFlag,
    UncertaintyType,
)
from reasoning_engine.provider import ClaudeProvider, LLMProvider, OpenAIProvider, get_provider
from reasoning_engine.engine import ReasoningEngine

__all__ = [
    "ReasoningEngine",
    "LLMProvider",
    "ClaudeProvider",
    "OpenAIProvider",
    "get_provider",
    "SubQuestion",
    "SubQuestionType",
    "ReasoningDAG",
    "SearchResult",
    "Evidence",
    "EvidencePackage",
    "ReasoningStep",
    "ReasoningTrace",
    "UncertaintyType",
    "UncertaintyFlag",
    "UncertaintyAnalysis",
    "ConfidenceLevel",
    "ConfidenceBadge",
    "SynthesizedAnswer",
]
