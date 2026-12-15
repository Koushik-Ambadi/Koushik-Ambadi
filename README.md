# Hi, I'm Koushik Ambadi

I’m a Data & AI engineer building source-grounded retrieval, developer tools, and dependable AI-assisted systems.

My recurring design principle is simple: learned models can propose or rank, but authoritative data, deterministic checks, traceable evidence, and explicit approval should control consequential outcomes.

## Core engineering capabilities

| Capability | Evidence in public projects |
|---|---|
| Retrieval, RAG foundations & evaluation | [TestRX Retriever](https://github.com/Koushik-Ambadi/testrx_retriever) · [TestRX service](https://github.com/Koushik-Ambadi/testrxProduction) |
| Compiler-backed code intelligence & structural analysis | [Review Agent](https://github.com/Koushik-Ambadi/reviewAgent) · [Visualisation Tool](https://github.com/Koushik-Ambadi/visualisationTool) · [C Macro Generation](https://github.com/Koushik-Ambadi/generateCmacros) |
| Python services, typed APIs & governed data | [TestRX service](https://github.com/Koushik-Ambadi/testrxProduction) · [Variable Naming Service](https://github.com/Koushik-Ambadi/variable-naming-service) |
| MCP tools & bounded agent interfaces | [Review MCP](https://github.com/Koushik-Ambadi/review_mcp) |
| ML/LLM inference & evaluation harnesses | [AI Server Harness](https://github.com/Koushik-Ambadi/ai-server-harness) · [Variable Naming Service](https://github.com/Koushik-Ambadi/variable-naming-service) |
| Data extraction, transformation & reporting | [Opportunity Intelligence](https://github.com/Koushik-Ambadi/webscraping) · [Report Generation](https://github.com/Koushik-Ambadi/reportGeneration) · [Photo Album](https://github.com/Koushik-Ambadi/photo_album) |

These links show where each capability appears; they are not self-ratings. Detailed architecture, setup, tests, results, and limitations belong in each project’s README.

## Representative work

### [TestRX Retriever](https://github.com/Koushik-Ambadi/testrx_retriever)

A retrieval research project built around one controlled technical manual: canonical parsing, provenance-rich chunks, a frozen question set, comparable lexical and dense strategies, reranking, and explicit evaluation boundaries. Its separate [service repository](https://github.com/Koushik-Ambadi/testrxProduction) owns the later FastAPI, Qdrant, SQLite, and container boundary.

### [Review Agent](https://github.com/Koushik-Ambadi/reviewAgent)

A policy-driven review and code-intelligence system for embedded C repositories. It combines compilation-aware facts, canonical graph projections, bounded exploration, review evidence, and model-assisted remediation while preserving the distinction between structural evidence and proven runtime semantics.

### [Review MCP](https://github.com/Koushik-Ambadi/review_mcp)

A focused MCP boundary over saved review evidence, policies, and tools. It keeps the interface separate from the deeper analysis authority and makes error behavior explicit; live-client and deployment evidence remain limited.

### [Variable Naming Service](https://github.com/Koushik-Ambadi/variable-naming-service)

A FastAPI workflow that prefers governed terminology, uses an LLM only to propose missing names, and requires approval before acceptance—one compact example of deterministic-first AI integration.

## Selected labs

Earlier and narrower projects remain useful when they answer a distinct engineering question: [AI inference measurement](https://github.com/Koushik-Ambadi/ai-server-harness), [structural call-graph exploration](https://github.com/Koushik-Ambadi/visualisationTool), and [C macro generation](https://github.com/Koushik-Ambadi/generateCmacros). I treat these as experiments, not equivalent to the representative systems above.

## How I work

- Separate verified facts, measurements, interpretations, and open questions.
- Prefer typed boundaries, reproducible fixtures, explicit failure behavior, and auditable state.
- Preserve decisions, rejected alternatives, rollbacks, and limitations—not only the final design.
- Match claims to project maturity: research, prototype, verified application, and production operation are different things.

Python is the common thread across most of this work, with FastAPI, Pydantic, SQLite, Docker, retrieval and ranking tools, compiler interfaces, MCP, and synthetic regression fixtures used where the problem calls for them.
