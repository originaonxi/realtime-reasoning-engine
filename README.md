# Real-Time Reasoning Engine

**Making AI reasoning transparent, auditable, and observable.**

> Current LLM systems are black boxes. You ask a question, you get an answer, you have no idea how confident the model is, what evidence it used, or where it might be wrong. This system makes the reasoning process fully transparent — every inference explicit, every source cited, every uncertainty quantified.

---

## Architecture

```
                    ┌─────────────────────────────────────────┐
                    │           Complex Question               │
                    └────────────────┬────────────────────────┘
                                     │
                    ┌────────────────▼────────────────────────┐
                    │    STAGE 1: DECOMPOSITION                │
                    │    Question → Directed Acyclic Graph      │
                    │    • Atomic sub-questions                 │
                    │    • Type classification                  │
                    │    • Dependency mapping                   │
                    │    • Live data requirements               │
                    └────────────────┬────────────────────────┘
                                     │
                    ┌────────────────▼────────────────────────┐
                    │    STAGE 2: EVIDENCE GATHERING            │
                    │    Sub-questions → Evidence + Provenance  │
                    │    • 3 diverse search queries per node    │
                    │    • Web search + parsing                 │
                    │    • Relevance & recency scoring          │
                    │    • Claim extraction with attribution    │
                    │    • Cross-source deduplication           │
                    └────────────────┬────────────────────────┘
                                     │
                    ┌────────────────▼────────────────────────┐
                    │    STAGE 3: STEP-BY-STEP REASONING       │
                    │    Evidence + DAG → Reasoning Trace       │
                    │    • DAG-ordered traversal                │
                    │    • Explicit inference at each step      │
                    │    • Evidence citation                    │
                    │    • Conflict detection                   │
                    │    • Confidence assignment                │
                    └────────────────┬────────────────────────┘
                                     │
                    ┌────────────────▼────────────────────────┐
                    │    STAGE 4: UNCERTAINTY QUANTIFICATION    │
                    │    Reasoning Trace → Uncertainty Map      │
                    │    • Confidence propagation through DAG   │
                    │    • Weakest link identification          │
                    │    • Epistemic vs aleatoric distinction   │
                    │    • Human-readable uncertainty flags     │
                    └────────────────┬────────────────────────┘
                                     │
                    ┌────────────────▼────────────────────────┐
                    │    STAGE 5: SYNTHESIS                     │
                    │    Everything → Auditable Answer          │
                    │    • Inline citations [1], [2], [3]       │
                    │    • Confidence badge                     │
                    │    • Key uncertainties surfaced           │
                    │    • Full audit trail preserved           │
                    └────────────────┬────────────────────────┘
                                     │
              ┌──────────────────────▼──────────────────────────┐
              │                  FINAL OUTPUT                     │
              │  ┌──────────┐  ┌──────────┐  ┌───────────────┐  │
              │  │ VERIFIED  │  │  LIKELY   │  │  SPECULATIVE  │  │
              │  │ Answer +  │  │ Answer +  │  │  Answer +     │  │
              │  │ Citations │  │ Citations │  │  Caveats      │  │
              │  └──────────┘  └──────────┘  └───────────────┘  │
              │                                                   │
              │  + Complete reasoning DAG                          │
              │  + Step-by-step reasoning trace                   │
              │  + Uncertainty analysis                            │
              │  + Source citations with provenance                │
              └───────────────────────────────────────────────────┘
```

## The Problem

When you ask GPT-4 or Claude a complex question, you get a fluent, confident-sounding answer. But you have no way to know:

- **What evidence** the model actually used vs. hallucinated
- **How confident** it really is (vs. performing confidence)
- **Where reasoning might break down** (which assumptions are weakest)
- **What it cannot verify** vs. what it chose not to mention
- **Whether evidence conflicts** and how conflicts were resolved

This is the **black-box reasoning problem** — and it's one of the core obstacles to trustworthy AI systems.

## The Solution

This engine makes reasoning **observable**. Every step is explicit:

1. **Decomposition is visible**: You see exactly how the question was broken down and why
2. **Evidence has provenance**: Every claim is traced to a specific source
3. **Reasoning is step-by-step**: Each inference is documented with supporting evidence
4. **Confidence is quantified**: Not just a vague "I think" — numeric confidence propagated through the reasoning chain
5. **Uncertainty is typed**: Epistemic (we could know but don't) vs. aleatoric (inherently unknowable)

The result: an answer you can **audit**, not just read.

## Quick Start

```bash
# Clone and install
git clone https://github.com/yourusername/realtime-reasoning-engine
cd realtime-reasoning-engine
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env with your API key(s)

# Run interactively
python cli.py

# Run with a question
python cli.py "What are the geopolitical risks to AI chip supply chains?"

# Run with OpenAI instead of Claude
python cli.py --provider openai "Your question here"

# Run demo showcase
python demo.py --all
python demo.py --question 1
```

## The 5 Demo Questions

Each demo tests a different reasoning capability:

| # | Question | Tests |
|---|----------|-------|
| 1 | *"What are the current geopolitical risks to AI chip supply chains?"* | Live data + multi-step reasoning. Must fetch current events, identify multiple risk factors, and synthesize across geopolitics, economics, and technology. |
| 2 | *"Is Sam Altman's vision for AGI fundamentally different from Demis Hassabis's?"* | Analytical synthesis. Must find and compare specific claims, reason about philosophical differences, and acknowledge uncertainty about private views. |
| 3 | *"What is the strongest current argument against scaling laws continuing to hold?"* | Live research + uncertainty. Must find cutting-edge technical arguments and honestly quantify how uncertain the debate is. |
| 4 | *"How does Grok's training approach differ from Claude's based on what is publicly known?"* | Uncertainty flagging. Both companies reveal limited details — the engine must resist confabulating and flag what isn't known. |
| 5 | *"What would have to be true for AI to cause human extinction by 2040?"* | Speculative reasoning. Must identify concrete preconditions, distinguish epistemic from aleatoric uncertainty, and maintain intellectual rigor about unknowns. |

## Why This Matters for Alignment

Observable reasoning is a prerequisite for safe AI:

- **Auditable = Safer**: If you can see every step of the reasoning chain, you can identify where it goes wrong
- **Uncertainty awareness**: A system that knows what it doesn't know is more trustworthy than one that's always confident
- **Evidence grounding**: Forcing citation of sources makes hallucination visible, not hidden
- **Conflict detection**: When evidence disagrees, the system surfaces it rather than silently choosing one side
- **Epistemic humility**: The system explicitly distinguishes "I don't know" from "this is unknowable"

This connects directly to interpretability research — but operates at the **reasoning level** rather than the **activation level**. Instead of trying to understand what individual neurons do (bottom-up interpretability), this system makes the reasoning process itself transparent (top-down interpretability).

Both approaches are complementary. Mechanistic interpretability tells you *what the model learned*. Observable reasoning tells you *how the model is using what it learned*.

## Why This Matters

### For xAI
Grok aims to be maximally helpful and truthful. Observable reasoning chains are a concrete mechanism for truthfulness — not just training the model to say true things, but making the reasoning auditable so users can verify. This also directly supports xAI's mission of understanding the universe: a reasoning engine that shows its work enables collaborative human-AI investigation.

### For OpenAI
As models become more capable, the alignment problem becomes: how do you trust a system smarter than you? Observable reasoning is one answer — you can audit the chain even if you couldn't have produced it yourself. This extends chain-of-thought research into a production system.

### For Anthropic
Constitutional AI defines principles, but how do you verify they're being followed in complex reasoning? Observable chains make constitutional compliance auditable. Every inference can be checked against principles. This is alignment made practical.

## Technical Design

See [DESIGN.md](DESIGN.md) for the complete technical architecture document, including:
- Every design decision and its rationale
- The DAG structure explained
- How uncertainty propagates through the reasoning chain
- Comparison to existing approaches (ReAct, Chain-of-Thought, RAG)
- What this enables that nothing else does

## Project Structure

```
reasoning_engine/
├── models.py        # Typed data models (Pydantic) — the shared language
├── provider.py      # LLM abstraction (Claude/OpenAI) — configurable backend
├── decomposer.py    # Stage 1: Question → Reasoning DAG
├── searcher.py      # Stage 2: Sub-questions → Evidence with provenance
├── reasoner.py      # Stage 3: Evidence + DAG → Reasoning trace
├── uncertainty.py   # Stage 4: Trace → Uncertainty analysis (pure computation)
├── synthesizer.py   # Stage 5: Everything → Auditable answer
└── engine.py        # Orchestrator — streams all 5 stages
cli.py               # Rich terminal interface — real-time visualization
demo.py              # 5 showcase questions
```

## License

MIT
