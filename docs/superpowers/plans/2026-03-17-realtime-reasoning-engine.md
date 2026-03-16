# Real-Time Reasoning Engine — Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a production-grade real-time reasoning engine that decomposes questions into DAGs, gathers evidence, reasons step-by-step with confidence scoring, quantifies uncertainty, and synthesizes auditable answers with inline citations.

**Architecture:** 5-stage pipeline (Decompose → Search → Reason → Uncertainty → Synthesize) orchestrated by an engine that streams progress via Rich terminal UI. LLM calls go through a configurable provider abstraction (Claude default, OpenAI swappable). All data flows through typed Pydantic models representing a reasoning DAG.

**Tech Stack:** Python 3.11+, Anthropic SDK, OpenAI SDK, requests, BeautifulSoup4, Rich, Pydantic, python-dotenv, pytest

---

## File Structure

```
realtime-reasoning-engine/
├── reasoning_engine/
│   ├── __init__.py          # Package exports
│   ├── models.py            # All data models (DAG, Evidence, Confidence, etc.)
│   ├── provider.py          # LLM provider abstraction (Claude/OpenAI)
│   ├── decomposer.py        # Stage 1: Question → DAG of sub-questions
│   ├── searcher.py          # Stage 2: Sub-questions → Evidence with provenance
│   ├── reasoner.py          # Stage 3: Evidence + DAG → Reasoning trace
│   ├── uncertainty.py       # Stage 4: Reasoning trace → Uncertainty analysis
│   ├── synthesizer.py       # Stage 5: Everything → Final auditable answer
│   └── engine.py            # Orchestrator: runs all 5 stages, streams events
├── cli.py                   # Rich terminal UI
├── demo.py                  # 5 showcase questions
├── tests/
│   ├── __init__.py
│   ├── test_models.py
│   ├── test_provider.py
│   ├── test_decomposer.py
│   ├── test_searcher.py
│   ├── test_reasoner.py
│   ├── test_uncertainty.py
│   ├── test_synthesizer.py
│   └── test_engine.py
├── requirements.txt
├── .env.example
├── README.md
├── DESIGN.md
└── pyproject.toml
```

---

## Chunk 1: Foundation (models.py, provider.py, project setup)

### Task 1: Project Initialization

**Files:**
- Create: `pyproject.toml`
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `reasoning_engine/__init__.py`

- [ ] **Step 1:** Create `requirements.txt` with all dependencies
- [ ] **Step 2:** Create `pyproject.toml` with project metadata
- [ ] **Step 3:** Create `.env.example` with `ANTHROPIC_API_KEY=` and `OPENAI_API_KEY=`
- [ ] **Step 4:** Create `reasoning_engine/__init__.py` with version and exports
- [ ] **Step 5:** `git init && git add -A && git commit -m "chore: initialize project structure"`

### Task 2: Data Models (models.py)

**Files:**
- Create: `reasoning_engine/models.py`
- Create: `tests/test_models.py`

All typed Pydantic models:
- `SubQuestion`: id, text, type (factual/analytical/speculative), dependencies list, requires_live_data bool
- `ReasoningDAG`: question, sub_questions list, edges (dependency pairs)
- `SearchResult`: url, title, snippet, relevance_score, recency_score, fetched_at
- `Evidence`: claim, source (SearchResult), confidence, extracted_at
- `EvidencePackage`: sub_question_id, evidences list, search_queries used
- `ReasoningStep`: sub_question_id, known_facts, supporting_evidence, confidence (HIGH/MEDIUM/LOW/UNCERTAIN), conflicts, unverifiable list
- `ReasoningTrace`: steps list, ordered by DAG traversal
- `UncertaintyType`: enum (EPISTEMIC/ALEATORIC)
- `UncertaintyAnalysis`: overall_confidence, weakest_links, uncertainty_flags, per_step confidence map
- `ConfidenceBadge`: enum (VERIFIED/LIKELY/UNCERTAIN/SPECULATIVE)
- `Citation`: claim, source_url, source_title
- `SynthesizedAnswer`: question, answer_text, confidence_badge, citations, audit_trail (full DAG + trace), key_uncertainties

- [ ] **Step 1:** Write tests for model creation, validation, DAG cycle detection
- [ ] **Step 2:** Run tests to verify they fail
- [ ] **Step 3:** Implement all models
- [ ] **Step 4:** Run tests to verify they pass
- [ ] **Step 5:** Commit

### Task 3: LLM Provider Abstraction (provider.py)

**Files:**
- Create: `reasoning_engine/provider.py`
- Create: `tests/test_provider.py`

Provider interface with:
- `LLMProvider` protocol: `complete(system, prompt, temperature) -> str`, `stream(system, prompt, temperature) -> AsyncIterator[str]`
- `ClaudeProvider(LLMProvider)`: uses anthropic SDK, model configurable (default claude-sonnet-4-6)
- `OpenAIProvider(LLMProvider)`: uses openai SDK, model configurable (default gpt-4o)
- `get_provider(name="claude") -> LLMProvider`: factory function, reads API keys from env
- JSON extraction helper: `extract_json(text) -> dict` — robust parsing from LLM output

- [ ] **Step 1:** Write tests for provider factory, JSON extraction
- [ ] **Step 2:** Run tests to verify they fail
- [ ] **Step 3:** Implement providers
- [ ] **Step 4:** Run tests to verify they pass
- [ ] **Step 5:** Commit

---

## Chunk 2: Pipeline Stages (decomposer, searcher, reasoner, uncertainty, synthesizer)

### Task 4: Question Decomposer (decomposer.py)

**Files:**
- Create: `reasoning_engine/decomposer.py`
- Create: `tests/test_decomposer.py`

- `async decompose(question: str, provider: LLMProvider) -> ReasoningDAG`
- Sends structured prompt to LLM asking it to break question into atomic sub-questions
- Prompt instructs: identify type (factual/analytical/speculative), dependencies, whether live data needed
- Parses JSON response into ReasoningDAG
- Validates DAG is acyclic (topological sort)
- Returns DAG with sub-questions ordered by dependency

- [ ] **Step 1:** Write tests (mock provider, verify DAG structure, cycle detection)
- [ ] **Step 2:** Implement decomposer with prompt engineering
- [ ] **Step 3:** Tests pass, commit

### Task 5: Evidence Searcher (searcher.py)

**Files:**
- Create: `reasoning_engine/searcher.py`
- Create: `tests/test_searcher.py`

- `async search_evidence(sub_question: SubQuestion, provider: LLMProvider) -> EvidencePackage`
- `async gather_all_evidence(dag: ReasoningDAG, provider: LLMProvider) -> dict[str, EvidencePackage]`
- For each sub-question requiring live data:
  1. Use LLM to generate 3 diverse search queries
  2. Fetch results via requests + BeautifulSoup (with timeout, error handling)
  3. Score relevance (LLM-assisted) and recency
  4. Extract key claims with source attribution
  5. Deduplicate across sources
- Graceful degradation: if search fails, note it and continue with parametric knowledge

- [ ] **Step 1:** Write tests (mock HTTP responses, verify evidence extraction)
- [ ] **Step 2:** Implement searcher
- [ ] **Step 3:** Tests pass, commit

### Task 6: Step-by-Step Reasoner (reasoner.py)

**Files:**
- Create: `reasoning_engine/reasoner.py`
- Create: `tests/test_reasoner.py`

- `async reason(dag: ReasoningDAG, evidence: dict[str, EvidencePackage], provider: LLMProvider) -> ReasoningTrace`
- Processes nodes in topological order
- For each node, sends prompt with: sub-question, available evidence, prior reasoning steps (for dependencies)
- LLM produces: known facts, supporting evidence, confidence level, conflicts, unverifiable claims
- Each step is a `ReasoningStep` — fully explicit inference chain

- [ ] **Step 1:** Write tests (mock provider, verify trace structure, topological ordering)
- [ ] **Step 2:** Implement reasoner
- [ ] **Step 3:** Tests pass, commit

### Task 7: Uncertainty Quantification (uncertainty.py)

**Files:**
- Create: `reasoning_engine/uncertainty.py`
- Create: `tests/test_uncertainty.py`

- `analyze_uncertainty(trace: ReasoningTrace, dag: ReasoningDAG) -> UncertaintyAnalysis`
- Pure computation (no LLM calls):
  - Maps confidence levels to scores: HIGH=0.9, MEDIUM=0.7, LOW=0.4, UNCERTAIN=0.2
  - Propagates confidence through DAG: parent confidence = min(own, weakest dependency)
  - Overall = weighted average of leaf node confidences
  - Identifies weakest links (bottom 20% confidence steps)
  - Classifies uncertainty: epistemic (could be resolved with more data) vs aleatoric (inherently uncertain)
  - Generates human-readable flags: "This answer depends heavily on [X] which I am uncertain about"

- [ ] **Step 1:** Write thorough tests (confidence propagation, edge cases)
- [ ] **Step 2:** Implement uncertainty analysis
- [ ] **Step 3:** Tests pass, commit

### Task 8: Answer Synthesizer (synthesizer.py)

**Files:**
- Create: `reasoning_engine/synthesizer.py`
- Create: `tests/test_synthesizer.py`

- `async synthesize(question: str, dag: ReasoningDAG, trace: ReasoningTrace, uncertainty: UncertaintyAnalysis, evidence: dict[str, EvidencePackage], provider: LLMProvider) -> SynthesizedAnswer`
- Sends all context to LLM with prompt to produce:
  - Coherent answer combining all sub-answers
  - Inline citations: every claim tagged [1], [2], etc.
  - Confidence badge based on uncertainty analysis thresholds
  - Key uncertainties highlighted
- Maps overall confidence to badge: ≥0.85 VERIFIED, ≥0.65 LIKELY, ≥0.4 UNCERTAIN, <0.4 SPECULATIVE

- [ ] **Step 1:** Write tests (mock provider, verify citation format, badge assignment)
- [ ] **Step 2:** Implement synthesizer
- [ ] **Step 3:** Tests pass, commit

---

## Chunk 3: Orchestration, CLI, Demo, and Documentation

### Task 9: Engine Orchestrator (engine.py)

**Files:**
- Create: `reasoning_engine/engine.py`
- Create: `tests/test_engine.py`

- `ReasoningEngine` class:
  - `__init__(provider_name="claude")` — initializes provider
  - `async reason(question: str, callbacks: EventCallbacks | None) -> SynthesizedAnswer`
  - `EventCallbacks` protocol: `on_stage_start(stage)`, `on_stage_complete(stage, result)`, `on_sub_question(sq)`, `on_evidence(ev)`, `on_reasoning_step(step)`, `on_uncertainty(analysis)`, `on_synthesis(answer)`
- Orchestrates: decompose → search → reason → uncertainty → synthesize
- Streams events via callbacks for real-time UI updates
- Handles errors gracefully at each stage

- [ ] **Step 1:** Write tests (mock all stages, verify orchestration order, callback invocation)
- [ ] **Step 2:** Implement engine
- [ ] **Step 3:** Tests pass, commit

### Task 10: Rich Terminal CLI (cli.py)

**Files:**
- Create: `cli.py`

- Beautiful Rich-based terminal UI
- Implements `EventCallbacks` to render each stage in real time
- Layout: header panel, stage progress, live reasoning display, final answer panel
- Uses Rich: `Console`, `Panel`, `Tree`, `Table`, `Progress`, `Live`, `Markdown`, `Syntax`
- Color-coded confidence badges
- Streaming: each stage appears as it completes, sub-steps stream within stages
- Entry point: `python cli.py "your question here"` or interactive mode

- [ ] **Step 1:** Implement CLI with all Rich components
- [ ] **Step 2:** Manual test with a simple question
- [ ] **Step 3:** Commit

### Task 11: Demo Runner (demo.py)

**Files:**
- Create: `demo.py`

- 5 showcase questions (as specified)
- Runs each through the engine sequentially
- Rich formatting for each demo
- Can run single demo: `python demo.py --question 1`
- Can run all: `python demo.py --all`

- [ ] **Step 1:** Implement demo runner
- [ ] **Step 2:** Commit

### Task 12: README.md

**Files:**
- Create: `README.md`

- Research paper style: problem → solution → architecture → results
- ASCII architecture diagram
- Why this matters for alignment
- How to run
- Demo questions and what they demonstrate
- Connection to interpretability research
- "Why [company] should care" sections

- [ ] **Step 1:** Write README
- [ ] **Step 2:** Commit

### Task 13: DESIGN.md

**Files:**
- Create: `DESIGN.md`

- Every design decision with rationale
- DAG structure explained with examples
- Uncertainty propagation math
- Comparison to ReAct, CoT, RAG
- What was tried and rejected
- What this enables that nothing else does

- [ ] **Step 1:** Write DESIGN.md
- [ ] **Step 2:** Commit
