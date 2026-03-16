# Real-Time Reasoning Engine — Technical Architecture

## Overview

This document covers every design decision in the system: what was chosen, why, what was rejected, and what this enables.

---

## 1. Core Insight: Reasoning as a Graph, Not a Chain

### The Problem with Chain-of-Thought

Chain-of-thought (CoT) prompting produces *linear* reasoning — step A leads to step B leads to step C. But complex questions don't have linear dependency structures. The question "What are the geopolitical risks to AI chip supply chains?" has at least four independent sub-problems (US-China relations, TSMC concentration, export controls, alternative supply) that converge into a synthesis.

### Why a DAG

A Directed Acyclic Graph captures the actual structure of complex reasoning:

```
         ┌─── sq_1: What chips do AI systems need?
         │
question ├─── sq_2: Where are these chips manufactured? ──┐
         │                                                  │
         ├─── sq_3: What export controls exist? ───────────┼─── sq_6: Overall risk?
         │                                                  │
         ├─── sq_4: What are US-China tensions? ───────────┘
         │
         └─── sq_5: What alternatives exist?  ─────────────┘
```

**What this enables:**
- **Parallel evidence gathering**: Independent nodes can be searched simultaneously
- **Explicit dependencies**: You can see exactly which conclusions depend on which evidence
- **Targeted uncertainty**: When one node is uncertain, you can trace exactly which downstream conclusions are affected
- **Compositional reasoning**: Each node is an atomic reasoning unit — small enough to verify

### What was rejected

**Linear chains**: Too restrictive for complex questions. A chain forces artificial sequencing where none exists.

**Full graphs (with cycles)**: Cycles in reasoning indicate circular logic. Enforcing acyclicity is a feature, not a limitation — it forces the decomposer to produce well-structured reasoning plans.

**Trees**: Trees can't represent convergent reasoning where multiple sub-questions feed into a single synthesis node. DAGs can.

---

## 2. The Five-Stage Pipeline

### Why exactly five stages?

Each stage has a single responsibility and a clear interface:

| Stage | Input | Output | LLM? | Why separate? |
|-------|-------|--------|------|---------------|
| Decompose | Question | DAG | Yes | Separates planning from execution |
| Search | Sub-questions | Evidence | Yes* | Separates data gathering from reasoning |
| Reason | DAG + Evidence | Trace | Yes | The core inference step |
| Uncertainty | Trace + DAG | Analysis | **No** | Pure computation — deterministic, auditable |
| Synthesize | Everything | Answer | Yes | Separates reasoning from communication |

*Search uses LLM for query generation and claim extraction, but the actual search is deterministic.

**Key design decision: Uncertainty is LLM-free.** This is deliberate. If you ask an LLM "how confident are you?", it will produce a plausible-sounding answer that may not reflect its actual uncertainty. Instead, we compute uncertainty from the *structure* of the reasoning — confidence levels assigned at each step, propagated through the DAG. This is more honest than self-reported confidence.

### What was rejected

**Single-pass reasoning**: Asking the LLM to do everything in one prompt produces unauditable output. You can't isolate where reasoning went wrong.

**Two-stage (search + answer)**: This is what RAG does. It conflates evidence gathering with reasoning and synthesis, making the process opaque.

**Six+ stages**: Considered separating "claim verification" as its own stage, but this creates unnecessary complexity. Verification happens naturally during reasoning when evidence is compared.

---

## 3. The Provider Abstraction

### Design

```python
class LLMProvider(ABC):
    async def complete(*, system, prompt, temperature, max_tokens) -> str
    async def stream(*, system, prompt, temperature, max_tokens) -> AsyncIterator[str]
    async def complete_json(*, system, prompt, temperature, max_tokens) -> dict
```

### Why abstract?

1. **Portfolio signal**: Reviewers at any company can run it with their own API
2. **Testing**: Easy to mock for unit tests
3. **Future-proofing**: New providers (Gemini, Llama, local models) require only implementing the interface
4. **A/B comparison**: Run the same question through Claude and GPT-4 to compare reasoning

### Why `complete_json` is on the base class

Every stage needs structured output. The JSON extraction logic (handling code fences, finding JSON in mixed text) is provider-independent. Putting it on the base class means stages don't need to handle parsing themselves.

### What was rejected

**LangChain/LiteLLM**: These add significant dependency overhead and abstraction layers that obscure what's actually happening. For a system about transparency, the provider layer should itself be transparent. Our abstraction is ~150 lines.

---

## 4. Evidence Gathering Strategy

### Three diverse queries per sub-question

When a human researches a question, they don't search the same thing three times with different words. They approach from different angles:

- Factual angle: "TSMC market share AI chips 2024"
- Analytical angle: "risks semiconductor concentration single manufacturer"
- Recent events angle: "latest TSMC supply chain disruption"

The LLM generates these diverse queries because keyword-based diversification (just swapping synonyms) misses conceptual diversity.

### DuckDuckGo HTML search

**Why DuckDuckGo**: No API key required, HTML endpoint is simple to parse, and it returns decent results. This keeps the barrier to running the system as low as possible.

**What was rejected**:
- **Google Custom Search API**: Requires setup, has quotas, adds a billing dependency
- **Bing API**: Same issues
- **SerpAPI**: Paid service, adds a dependency for a demo system
- **No search at all**: Some RAG systems skip search entirely and rely on parametric knowledge. But the whole point is evidence-grounded reasoning.

### Graceful degradation

If search fails (network error, rate limiting, parsing failure), the system continues with parametric knowledge and flags the failure. This is critical — a reasoning system that crashes on network errors isn't production-grade.

---

## 5. Uncertainty Quantification

### The Math

**Per-node confidence**: Each reasoning step gets a discrete confidence level mapped to a score:
```
HIGH = 0.9    (strong evidence, clear reasoning)
MEDIUM = 0.7  (decent evidence, some gaps)
LOW = 0.4     (weak evidence, significant uncertainty)
UNCERTAIN = 0.2  (minimal evidence, largely speculative)
```

**Propagation through DAG**: A conclusion is only as strong as its weakest input:
```
propagated_confidence(node) = min(
    own_confidence(node),
    min(propagated_confidence(dep) for dep in dependencies)
)
```

This is deliberately conservative. If your conclusion depends on a LOW-confidence sub-answer, your conclusion cannot be HIGH-confidence regardless of how good your reasoning is.

**Overall confidence**: Weighted average of propagated confidences at leaf nodes (nodes with no dependents — the final conclusions).

### Epistemic vs. Aleatoric

This distinction is borrowed from Bayesian statistics and is critical for honest reasoning:

- **Epistemic uncertainty**: "I don't know because I lack information." This could be resolved with more data. Example: "What is TSMC's current chip yield?" — this has a definite answer, we just might not have it.

- **Aleatoric uncertainty**: "Nobody knows because this is inherently uncertain." This can't be resolved with more data. Example: "Will China invade Taiwan in 2025?" — this is genuinely unknowable.

The system classifies based on sub-question type:
- FACTUAL → typically epistemic
- ANALYTICAL → typically epistemic (more analysis could help)
- SPECULATIVE → typically aleatoric

### What was rejected

**LLM-based uncertainty**: Asking the model "how confident are you on a scale of 1-10?" produces calibrated-sounding but unreliable numbers. Research shows LLMs are poorly calibrated on self-reported confidence.

**Monte Carlo sampling**: Running the same question multiple times and measuring variance. This would be more rigorous but 5-10x more expensive in API calls. A production system needs practical uncertainty quantification.

**Bayesian networks**: Formally correct but requires specifying prior distributions, which introduces another source of subjective judgement. The discrete confidence levels are a pragmatic middle ground.

---

## 6. Comparison to Existing Approaches

### vs. Chain-of-Thought (CoT)

CoT produces linear reasoning traces within a single LLM call. This system produces **structured** reasoning across multiple calls with explicit evidence.

| Feature | CoT | This System |
|---------|-----|-------------|
| Structure | Linear | DAG |
| Evidence | Parametric only | Live search + parametric |
| Confidence | Implicit | Explicit, quantified |
| Auditability | Read the chain | Full structured audit trail |
| Uncertainty | None | Typed (epistemic/aleatoric) |

### vs. ReAct (Reasoning + Acting)

ReAct interleaves reasoning and action (tool use) in a single loop. This system separates them into stages.

| Feature | ReAct | This System |
|---------|-------|-------------|
| Planning | Implicit | Explicit DAG |
| Search strategy | One query at a time | 3 diverse queries per node |
| Reasoning structure | Flat loop | Hierarchical DAG |
| Uncertainty | None | Propagated through DAG |
| Auditability | Action log | Full reasoning trace |

### vs. RAG (Retrieval-Augmented Generation)

RAG retrieves documents and passes them to the LLM. This system is more structured — it decomposes, searches per sub-question, reasons explicitly, and quantifies uncertainty.

| Feature | RAG | This System |
|---------|-----|-------------|
| Query strategy | Single query | Multiple queries per sub-question |
| Reasoning | Black box | Explicit step-by-step |
| Confidence | None | Quantified with propagation |
| Source attribution | Chunk-level | Claim-level |
| Conflict handling | LLM resolves silently | Explicitly surfaced |

### What this enables that nothing else does

1. **Targeted debugging**: When an answer is wrong, you can identify *which specific sub-question* was answered incorrectly and *which evidence* led to the error.

2. **Confidence-aware decisions**: A SPECULATIVE badge means "this answer has significant uncertainty" — users can make informed decisions about whether to trust it.

3. **Uncertainty-aware follow-up**: The system tells you its weakest links. You can ask follow-up questions targeting exactly those gaps.

4. **Audit trails for high-stakes decisions**: In domains like medicine, law, or policy, being able to trace every claim to its source is not a nice-to-have — it's a requirement.

5. **Alignment observability**: If a model's reasoning is transparent, you can check whether it's following its intended principles at every step, not just in its final output.

---

## 7. Streaming Architecture

### Event-driven callbacks

The engine emits events as it processes:

```python
class EventCallbacks(Protocol):
    async def on_stage_start(stage, message) -> None
    async def on_decomposition(dag) -> None
    async def on_evidence(sub_question_id, package) -> None
    async def on_reasoning_step(step) -> None
    async def on_uncertainty(analysis) -> None
    async def on_synthesis(answer) -> None
```

The CLI implements these callbacks with Rich rendering. A web UI would implement them with WebSocket events. A logging system would implement them with structured logs.

### Why callbacks, not an event bus

Callbacks are simpler, typed, and synchronous to the pipeline. An event bus (pub/sub) would be appropriate for a multi-service architecture, but this is a single-process pipeline. The simplest correct solution wins.

---

## 8. What This System Does NOT Do (And Why)

- **Does not fine-tune models**: This is a reasoning *framework*, not a training system. It works with any LLM through the provider interface.
- **Does not claim to solve hallucination**: It makes hallucination *visible* through evidence grounding. If a claim has no citation, you can see that.
- **Does not replace human judgment**: It provides structured reasoning for humans to evaluate. The confidence badges are signals, not verdicts.
- **Does not guarantee correctness**: A VERIFIED badge means strong evidence and consistent reasoning, not absolute truth. The audit trail lets you verify for yourself.

---

## 9. Future Directions

- **Interactive refinement**: Let users challenge specific reasoning steps and trigger re-evaluation
- **Multi-model consensus**: Run the same question through multiple LLMs and compare reasoning chains
- **Formal verification**: For logical/mathematical sub-questions, verify reasoning steps with a theorem prover
- **Persistent evidence**: Cache and index evidence across queries to build a knowledge base
- **Web UI**: Real-time visualization of the reasoning DAG as it's being constructed
