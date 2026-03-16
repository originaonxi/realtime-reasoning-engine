"""
Reasoning Engine Orchestrator.

The central coordinator that runs the 5-stage reasoning pipeline:
  1. Decompose question → DAG
  2. Gather evidence for sub-questions
  3. Reason through DAG step-by-step
  4. Quantify uncertainty
  5. Synthesize final answer

Emits events at each stage for real-time UI streaming.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from reasoning_engine.models import (
    EvidencePackage,
    ReasoningDAG,
    ReasoningStep,
    ReasoningTrace,
    SynthesizedAnswer,
    UncertaintyAnalysis,
)
from reasoning_engine.provider import LLMProvider, get_provider


class EventCallbacks(Protocol):
    """Protocol for streaming engine events to a UI."""

    async def on_stage_start(self, stage: str, message: str) -> None: ...
    async def on_stage_complete(self, stage: str, result: Any) -> None: ...
    async def on_decomposition(self, dag: ReasoningDAG) -> None: ...
    async def on_evidence(self, sub_question_id: str, package: EvidencePackage) -> None: ...
    async def on_reasoning_step(self, step: ReasoningStep) -> None: ...
    async def on_uncertainty(self, analysis: UncertaintyAnalysis) -> None: ...
    async def on_synthesis(self, answer: SynthesizedAnswer) -> None: ...
    async def on_error(self, stage: str, error: str) -> None: ...


@dataclass
class NoOpCallbacks:
    """Default callbacks that do nothing — used when no UI is attached."""

    async def on_stage_start(self, stage: str, message: str) -> None:
        pass

    async def on_stage_complete(self, stage: str, result: Any) -> None:
        pass

    async def on_decomposition(self, dag: ReasoningDAG) -> None:
        pass

    async def on_evidence(self, sub_question_id: str, package: EvidencePackage) -> None:
        pass

    async def on_reasoning_step(self, step: ReasoningStep) -> None:
        pass

    async def on_uncertainty(self, analysis: UncertaintyAnalysis) -> None:
        pass

    async def on_synthesis(self, answer: SynthesizedAnswer) -> None:
        pass

    async def on_error(self, stage: str, error: str) -> None:
        pass


@dataclass
class EngineMetrics:
    """Timing and performance metrics for the reasoning run."""

    total_start: float = 0.0
    stage_times: dict[str, float] = field(default_factory=dict)
    sub_questions_count: int = 0
    evidence_count: int = 0
    search_failures: int = 0

    @property
    def total_time(self) -> float:
        return time.time() - self.total_start if self.total_start else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_time_seconds": round(self.total_time, 2),
            "stage_times_seconds": {k: round(v, 2) for k, v in self.stage_times.items()},
            "sub_questions_count": self.sub_questions_count,
            "evidence_count": self.evidence_count,
            "search_failures": self.search_failures,
        }


class ReasoningEngine:
    """
    The main orchestrator for the reasoning pipeline.

    Usage:
        engine = ReasoningEngine(provider_name="claude")
        answer = await engine.reason("What is the current state of AI regulation?")
    """

    def __init__(
        self,
        provider_name: str = "claude",
        provider: Optional[LLMProvider] = None,
        **provider_kwargs: Any,
    ):
        """
        Initialize the engine.

        Args:
            provider_name: "claude" or "openai"
            provider: Pre-configured provider (overrides provider_name)
            **provider_kwargs: Passed to provider constructor
        """
        self.provider = provider or get_provider(provider_name, **provider_kwargs)
        self.metrics = EngineMetrics()

    async def reason(
        self,
        question: str,
        callbacks: Optional[EventCallbacks] = None,
    ) -> SynthesizedAnswer:
        """
        Run the full reasoning pipeline on a question.

        Args:
            question: The question to reason about
            callbacks: Optional event callbacks for real-time UI updates

        Returns:
            SynthesizedAnswer with full audit trail
        """
        from reasoning_engine.decomposer import decompose
        from reasoning_engine.reasoner import reason as reason_through
        from reasoning_engine.searcher import gather_all_evidence
        from reasoning_engine.synthesizer import synthesize
        from reasoning_engine.uncertainty import analyze_uncertainty

        cb = callbacks or NoOpCallbacks()
        self.metrics = EngineMetrics()
        self.metrics.total_start = time.time()

        # ── Stage 1: Decomposition ──────────────────────────────────────
        await cb.on_stage_start("decomposition", "Breaking question into sub-questions...")
        stage_start = time.time()

        try:
            dag = await decompose(question, self.provider)
        except Exception as e:
            await cb.on_error("decomposition", str(e))
            raise

        self.metrics.stage_times["decomposition"] = time.time() - stage_start
        self.metrics.sub_questions_count = len(dag.sub_questions)
        await cb.on_decomposition(dag)
        await cb.on_stage_complete("decomposition", dag)

        # ── Stage 2: Evidence Gathering ─────────────────────────────────
        await cb.on_stage_start("evidence", "Searching for evidence...")
        stage_start = time.time()

        async def on_evidence_found(sq_id: str, pkg: EvidencePackage) -> None:
            await cb.on_evidence(sq_id, pkg)

        try:
            evidence = await gather_all_evidence(
                dag, self.provider, on_evidence=on_evidence_found
            )
        except Exception as e:
            await cb.on_error("evidence", str(e))
            raise

        self.metrics.stage_times["evidence"] = time.time() - stage_start
        self.metrics.evidence_count = sum(
            len(pkg.evidences) for pkg in evidence.values()
        )
        self.metrics.search_failures = sum(
            1 for pkg in evidence.values() if pkg.search_failed
        )
        await cb.on_stage_complete("evidence", evidence)

        # ── Stage 3: Reasoning ──────────────────────────────────────────
        await cb.on_stage_start("reasoning", "Reasoning through evidence...")
        stage_start = time.time()

        async def on_step(step: ReasoningStep) -> None:
            await cb.on_reasoning_step(step)

        try:
            trace = await reason_through(dag, evidence, self.provider, on_step=on_step)
        except Exception as e:
            await cb.on_error("reasoning", str(e))
            raise

        self.metrics.stage_times["reasoning"] = time.time() - stage_start
        await cb.on_stage_complete("reasoning", trace)

        # ── Stage 4: Uncertainty Quantification ─────────────────────────
        await cb.on_stage_start("uncertainty", "Quantifying uncertainty...")
        stage_start = time.time()

        try:
            uncertainty = analyze_uncertainty(trace, dag)
        except Exception as e:
            await cb.on_error("uncertainty", str(e))
            raise

        self.metrics.stage_times["uncertainty"] = time.time() - stage_start
        await cb.on_uncertainty(uncertainty)
        await cb.on_stage_complete("uncertainty", uncertainty)

        # ── Stage 5: Synthesis ──────────────────────────────────────────
        await cb.on_stage_start("synthesis", "Synthesizing final answer...")
        stage_start = time.time()

        try:
            answer = await synthesize(
                question, dag, trace, uncertainty, evidence, self.provider
            )
        except Exception as e:
            await cb.on_error("synthesis", str(e))
            raise

        # Attach performance metadata
        answer.metadata = {
            "provider": self.provider.name,
            "model": self.provider.model,
            **self.metrics.to_dict(),
        }

        self.metrics.stage_times["synthesis"] = time.time() - stage_start
        await cb.on_synthesis(answer)
        await cb.on_stage_complete("synthesis", answer)

        return answer
