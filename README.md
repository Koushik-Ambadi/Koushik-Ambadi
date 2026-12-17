# Ambadi Koushik

> **AI/ML & Data Engineer building evidence-grounded AI systems, developer tools, and dependable Python applications.**

**[Portfolio](https://koushik-ambadi.github.io/)** · **[Case Studies](https://koushik-ambadi.github.io/work)** · **[Engineering Notes](https://koushik-ambadi.github.io/notes)** · **[Contact](https://koushik-ambadi.github.io/contact)**

I work where software engineering, data, and applied AI meet. Across research prototypes, developer tooling, and evolving applications, I’m most interested in systems that remain understandable when models are imperfect: authoritative source data, deterministic checks, typed interfaces, explicit approval, and evidence that can be traced back to its origin.

Long-form architecture case studies, engineering notes, and contact details live on **[koushik-ambadi.github.io](https://koushik-ambadi.github.io/)**. Some of my work is public and linked below. Other work is private; I describe its engineering scope without exposing repositories, client details, proprietary material, or unsupported outcomes.

## What I build

| | Engineering area | What that means in my work |
|---|---|---|
| 🔎 | **Retrieval and evaluation** | Canonical document models, provenance-aware chunks, controlled question sets, lexical and dense retrieval, reranking, and reproducible comparisons. |
| 🧭 | **Code intelligence and developer tools** | Compiler-derived facts, structural graphs, bounded exploration, policy checks, review evidence, and carefully constrained remediation. |
| 🤖 | **Dependable AI workflows** | Models propose, classify, or rank; deterministic rules, persisted evidence, human approval, and failure contracts retain authority. |
| 🧱 | **Python application systems** | Typed APIs, domain boundaries, local persistence, migrations, MCP tools, offline-capable interfaces, containers, and regression fixtures. |
| 📊 | **Data and experimentation** | Extraction, transformation, validation, analytics, synthetic tests, and separation of measured results from interpretation. |

## Selected public work

### [TestRX Retriever](https://github.com/Koushik-Ambadi/testrx_retriever) · `retrieval research` · [Case study](https://koushik-ambadi.github.io/work/testrx-retriever)

A source-grounded retrieval project built around one controlled technical manual. It reconstructs a canonical document with provenance, creates a chunking-independent question set, compares retrieval strategies, and records evaluation boundaries. The separate [TestRX service](https://github.com/Koushik-Ambadi/testrxProduction) ([case study](https://koushik-ambadi.github.io/work/testrx-production)) owns the later FastAPI, Qdrant, SQLite, and release-integrity boundary.

### [Review Agent](https://github.com/Koushik-Ambadi/reviewAgent) · `code intelligence` · [Case study](https://koushik-ambadi.github.io/work/review-agent)

A policy-driven review system for embedded C repositories. It combines compilation-aware facts, canonical graph projections, bounded exploration, review evidence, and model-assisted remediation while keeping structural analysis distinct from proven runtime behavior.

### [Review MCP](https://github.com/Koushik-Ambadi/review_mcp) · `agent interface`

A focused MCP layer over saved review evidence, policies, and tools. The interface remains separate from the deeper analysis authority and returns explicit failures rather than silently inventing unavailable evidence.

### [Variable Naming Service](https://github.com/Koushik-Ambadi/variable-naming-service) · `governed AI workflow`

A FastAPI workflow that prefers approved terminology, uses an LLM only to propose missing names, and places new suggestions into an approval path before acceptance.

## Selected private work

These systems contribute to my engineering experience and are summarized safely without private repository links:

- **Modular personal operations application** — typed Python domain services, MCP coordination, durable local data, an offline-first interface, and regression fixtures. This is an evolving private application, not a claim of internet-scale operation.
- **Evidence-driven analytics engines** — deterministic evaluation, time-aware data handling, traceable calculations, decision records, and explicit boundaries between observations and conclusions. No investment-performance claim is implied.
- **Domain ML and migration investigations** — dataset preparation, supervised fine-tuning mechanics, quantized inference experiments, and graph-assisted code or SQL transformation. Results remain bounded by the experiments actually completed.
- **Applied prototypes** — computer vision, predictive maintenance, model-generation, reporting, and multi-agent simulations used to investigate specific technical questions rather than presented as production systems.

## Capability map

| Capability | Public evidence |
|---|---|
| Retrieval, ranking, evaluation | [TestRX Retriever](https://github.com/Koushik-Ambadi/testrx_retriever), [TestRX service](https://github.com/Koushik-Ambadi/testrxProduction) |
| Compiler and structural intelligence | [Review Agent](https://github.com/Koushik-Ambadi/reviewAgent), [Visualisation Tool](https://github.com/Koushik-Ambadi/visualisationTool) |
| Python services and governed data | [TestRX service](https://github.com/Koushik-Ambadi/testrxProduction), [Variable Naming Service](https://github.com/Koushik-Ambadi/variable-naming-service) |
| MCP and bounded tool interfaces | [Review MCP](https://github.com/Koushik-Ambadi/review_mcp) |
| Model inference and evaluation harnesses | [AI Server Harness](https://github.com/Koushik-Ambadi/ai-server-harness) ([case study](https://koushik-ambadi.github.io/work/ai-server-harness)) |
| Quantitative analytics & extraction | [Modular Finance Workbench](https://github.com/Koushik-Ambadi/modular-finance-workbench), [Opportunity Intelligence](https://github.com/Koushik-Ambadi/webscraping), [Report Generation](https://github.com/Koushik-Ambadi/reportGeneration) |

## How I approach engineering

**Source evidence → deterministic processing → bounded model assistance → verification or approval → auditable result**

- I separate verified facts, measurements, interpretations, and open questions.
- I prefer typed boundaries, reproducible fixtures, explicit failure behavior, and inspectable state.
- I preserve decisions, alternatives, failed approaches, rollbacks, and limitations—not only the final design.
- I treat research, prototypes, verified applications, and production operation as different maturity levels.
- I use technologies because they fit the problem, not as an inventory of keywords.

<details>
<summary><strong>More public experiments and supporting tools</strong></summary>

- [AI Server Harness](https://github.com/Koushik-Ambadi/ai-server-harness) — inference execution, telemetry, and measurement-boundary experiments.
- [Visualisation Tool](https://github.com/Koushik-Ambadi/visualisationTool) — early structural call-graph exploration and identity lessons.
- [C Macro Generation](https://github.com/Koushik-Ambadi/generateCmacros) — a bounded code-generation experiment with compiler-verification findings.
- [Photo Album](https://github.com/Koushik-Ambadi/photo_album) — filesystem indexing and media-registration workflow.

</details>

## Explore more

Read deeper **[case studies](https://koushik-ambadi.github.io/work)**, **[engineering notes](https://koushik-ambadi.github.io/notes)** (covering retrieval metrics, `-100` loss-masking diagnostics, and synthetic defect fixtures), or reach out via **[contact](https://koushik-ambadi.github.io/contact)** at **[koushik-ambadi.github.io](https://koushik-ambadi.github.io/)**.

Python is the common thread across most of this work, often with FastAPI, Pydantic, SQLite, Docker, retrieval and ranking libraries, compiler interfaces, MCP, and synthetic regression fixtures.
