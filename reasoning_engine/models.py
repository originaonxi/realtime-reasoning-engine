"""
Core data models for the Real-Time Reasoning Engine.

Every stage of the pipeline produces and consumes typed, validated models.
The reasoning DAG is the central data structure — a directed acyclic graph
where nodes are sub-questions and edges are dependencies.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ─── Enums ───────────────────────────────────────────────────────────────────


class SubQuestionType(str, Enum):
    """Classification of what kind of reasoning a sub-question requires."""

    FACTUAL = "factual"  # Can be verified against data
    ANALYTICAL = "analytical"  # Requires synthesis/comparison
    SPECULATIVE = "speculative"  # Inherently uncertain, future-oriented


class ConfidenceLevel(str, Enum):
    """Discrete confidence levels for individual reasoning steps."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNCERTAIN = "uncertain"

    @property
    def score(self) -> float:
        """Numeric score for confidence propagation."""
        return {
            ConfidenceLevel.HIGH: 0.9,
            ConfidenceLevel.MEDIUM: 0.7,
            ConfidenceLevel.LOW: 0.4,
            ConfidenceLevel.UNCERTAIN: 0.2,
        }[self]


class ConfidenceBadge(str, Enum):
    """Overall answer confidence badge — the final user-facing signal."""

    VERIFIED = "verified"  # ≥0.85: strong evidence, high agreement
    LIKELY = "likely"  # ≥0.65: good evidence, some gaps
    UNCERTAIN = "uncertain"  # ≥0.40: significant gaps or conflicts
    SPECULATIVE = "speculative"  # <0.40: limited evidence, high uncertainty

    @classmethod
    def from_score(cls, score: float) -> ConfidenceBadge:
        """Map a numeric confidence score to a badge."""
        if score >= 0.85:
            return cls.VERIFIED
        elif score >= 0.65:
            return cls.LIKELY
        elif score >= 0.40:
            return cls.UNCERTAIN
        else:
            return cls.SPECULATIVE


class UncertaintyType(str, Enum):
    """Distinguishes types of uncertainty — critical for honest reasoning."""

    EPISTEMIC = "epistemic"  # Could be resolved with more information
    ALEATORIC = "aleatoric"  # Inherently unknowable, irreducible


# ─── Stage 1: Question Decomposition ────────────────────────────────────────


class SubQuestion(BaseModel):
    """An atomic unit of reasoning within the DAG."""

    id: str = Field(description="Unique identifier (e.g., 'sq_1')")
    text: str = Field(description="The sub-question text")
    type: SubQuestionType = Field(description="What kind of reasoning this requires")
    dependencies: list[str] = Field(
        default_factory=list,
        description="IDs of sub-questions that must be answered first",
    )
    requires_live_data: bool = Field(
        default=False,
        description="Whether this needs real-time search vs parametric knowledge",
    )


class ReasoningDAG(BaseModel):
    """
    Directed Acyclic Graph representing the decomposed reasoning plan.

    The original question is broken into sub-questions with explicit
    dependency relationships. The graph must be acyclic — if it isn't,
    the decomposition is malformed.
    """

    question: str = Field(description="The original question")
    sub_questions: list[SubQuestion] = Field(description="Nodes in the DAG")

    @property
    def edges(self) -> list[tuple[str, str]]:
        """Dependency edges as (dependency, dependent) pairs."""
        edges = []
        for sq in self.sub_questions:
            for dep in sq.dependencies:
                edges.append((dep, sq.id))
        return edges

    @property
    def node_ids(self) -> set[str]:
        return {sq.id for sq in self.sub_questions}

    @model_validator(mode="after")
    def validate_dag(self) -> ReasoningDAG:
        """Ensure the graph is actually acyclic and all dependencies exist."""
        node_ids = self.node_ids

        # Check all dependencies reference existing nodes
        for sq in self.sub_questions:
            for dep in sq.dependencies:
                if dep not in node_ids:
                    raise ValueError(
                        f"Sub-question '{sq.id}' depends on '{dep}' which doesn't exist"
                    )

        # Topological sort to detect cycles (Kahn's algorithm)
        in_degree: dict[str, int] = {sq.id: 0 for sq in self.sub_questions}
        adjacency: dict[str, list[str]] = {sq.id: [] for sq in self.sub_questions}

        for dep, dependent in self.edges:
            in_degree[dependent] += 1
            adjacency[dep].append(dependent)

        queue = [nid for nid, deg in in_degree.items() if deg == 0]
        visited = 0

        while queue:
            node = queue.pop(0)
            visited += 1
            for neighbor in adjacency[node]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if visited != len(self.sub_questions):
            raise ValueError("Reasoning DAG contains a cycle — decomposition is malformed")

        return self

    def topological_order(self) -> list[SubQuestion]:
        """Return sub-questions in dependency-respecting order."""
        in_degree: dict[str, int] = {sq.id: 0 for sq in self.sub_questions}
        adjacency: dict[str, list[str]] = {sq.id: [] for sq in self.sub_questions}
        sq_map = {sq.id: sq for sq in self.sub_questions}

        for dep, dependent in self.edges:
            in_degree[dependent] += 1
            adjacency[dep].append(dependent)

        queue = sorted([nid for nid, deg in in_degree.items() if deg == 0])
        result: list[SubQuestion] = []

        while queue:
            node = queue.pop(0)
            result.append(sq_map[node])
            for neighbor in sorted(adjacency[node]):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        return result

    def get_sub_question(self, sq_id: str) -> SubQuestion:
        """Look up a sub-question by ID."""
        for sq in self.sub_questions:
            if sq.id == sq_id:
                return sq
        raise KeyError(f"Sub-question '{sq_id}' not found in DAG")


# ─── Stage 2: Evidence Gathering ────────────────────────────────────────────


class SearchResult(BaseModel):
    """A single search result with metadata for scoring."""

    url: str
    title: str
    snippet: str
    relevance_score: float = Field(ge=0.0, le=1.0, description="How relevant to the query")
    recency_score: float = Field(
        ge=0.0, le=1.0, description="How recent (1.0 = very recent)"
    )
    fetched_at: datetime = Field(default_factory=datetime.utcnow)


class Evidence(BaseModel):
    """A specific claim extracted from a source, with full provenance."""

    claim: str = Field(description="The factual claim extracted")
    source: SearchResult = Field(description="Where this claim came from")
    confidence: ConfidenceLevel = Field(description="How reliable this evidence appears")
    extracted_at: datetime = Field(default_factory=datetime.utcnow)


class EvidencePackage(BaseModel):
    """All evidence gathered for a single sub-question."""

    sub_question_id: str
    search_queries: list[str] = Field(description="The diverse queries generated")
    evidences: list[Evidence] = Field(default_factory=list)
    search_failed: bool = Field(
        default=False, description="Whether search encountered errors"
    )
    failure_reason: Optional[str] = None


# ─── Stage 3: Step-by-Step Reasoning ────────────────────────────────────────


class ReasoningStep(BaseModel):
    """
    One step in the explicit reasoning chain.

    Every inference is documented: what we know, what supports it,
    how confident we are, where evidence conflicts, and what we can't verify.
    """

    sub_question_id: str
    sub_question_text: str
    known_facts: list[str] = Field(description="What we established as fact")
    supporting_evidence: list[str] = Field(
        description="Evidence citations supporting the facts"
    )
    confidence: ConfidenceLevel
    conflicts: list[str] = Field(
        default_factory=list,
        description="Where evidence contradicts itself",
    )
    unverifiable: list[str] = Field(
        default_factory=list,
        description="Claims we cannot verify with available evidence",
    )
    reasoning: str = Field(description="The explicit reasoning for this step")


class ReasoningTrace(BaseModel):
    """The complete chain of reasoning steps, ordered by DAG traversal."""

    steps: list[ReasoningStep] = Field(default_factory=list)

    def get_step(self, sq_id: str) -> Optional[ReasoningStep]:
        """Get the reasoning step for a specific sub-question."""
        for step in self.steps:
            if step.sub_question_id == sq_id:
                return step
        return None


# ─── Stage 4: Uncertainty Quantification ────────────────────────────────────


class UncertaintyFlag(BaseModel):
    """A specific uncertainty to surface to the user."""

    message: str = Field(
        description="Human-readable flag, e.g. 'This answer depends heavily on X'"
    )
    type: UncertaintyType
    related_sub_question_ids: list[str] = Field(default_factory=list)
    severity: float = Field(ge=0.0, le=1.0, description="How much this affects the answer")


class UncertaintyAnalysis(BaseModel):
    """Complete uncertainty quantification for the reasoning chain."""

    overall_confidence: float = Field(ge=0.0, le=1.0)
    per_step_confidence: dict[str, float] = Field(
        description="Sub-question ID → propagated confidence score"
    )
    weakest_links: list[str] = Field(
        description="Sub-question IDs with lowest confidence"
    )
    flags: list[UncertaintyFlag] = Field(default_factory=list)

    @property
    def confidence_badge(self) -> ConfidenceBadge:
        return ConfidenceBadge.from_score(self.overall_confidence)


# ─── Stage 5: Synthesis ─────────────────────────────────────────────────────


class Citation(BaseModel):
    """An inline citation linking a claim to its source."""

    index: int = Field(description="Citation number [1], [2], etc.")
    claim: str
    source_url: str
    source_title: str


class SynthesizedAnswer(BaseModel):
    """
    The final output: a fully auditable answer with citations,
    confidence, and the complete reasoning trail.
    """

    question: str
    answer_text: str = Field(description="The synthesized answer with inline [N] citations")
    confidence_badge: ConfidenceBadge
    citations: list[Citation] = Field(default_factory=list)
    key_uncertainties: list[str] = Field(
        description="Top uncertainties the user should know about"
    )
    reasoning_dag: ReasoningDAG = Field(description="The decomposition plan")
    reasoning_trace: ReasoningTrace = Field(description="Full step-by-step reasoning")
    uncertainty_analysis: UncertaintyAnalysis = Field(description="Uncertainty breakdown")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Timing, provider info, etc.",
    )


# ─── Engine Events (for streaming UI) ───────────────────────────────────────


class StageEvent(BaseModel):
    """Event emitted by the engine for real-time UI updates."""

    stage: str
    status: str  # "started", "progress", "completed", "error"
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
