# MedReg AI

### Agentic Medical Device Regulatory Intelligence

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Version](https://img.shields.io/badge/version-1.0.0-blue)
![Tests](https://img.shields.io/badge/tests-14%20passed-brightgreen)
![Status](https://img.shields.io/badge/status-portfolio%20prototype-orange)

MedReg AI is an AI engineering portfolio project
designed to support evidence-grounded regulatory
research across the European Union Medical Device
Regulation (EU MDR) and the EU Artificial
Intelligence Act.

The project combines retrieval-augmented generation
(RAG), hybrid information retrieval, neural reranking,
LLM tool calling, iterative agentic research,
citation identifier validation and automated evaluation
within an interactive Streamlit application.

## Project Objectives

- Build an evidence-grounded regulatory AI assistant.
- Compare semantic and hybrid retrieval architectures.
- Investigate neural reranking and rank fusion.
- Implement model-directed regulatory search tools.
- Support multi-step research across legislation.
- Monitor latency, token consumption and tool execution.
- Establish reproducible automated evaluation.

## Key Features

| Feature | Implementation |
|---|---|
| Baseline LLM | Direct language model generation |
| Standard RAG | Dense semantic vector retrieval |
| Hybrid RAG | BM25 and dense reciprocal rank fusion |
| Cross-Encoder RAG | Neural reranking |
| Weighted Fusion RAG | Hybrid and neural rank fusion |
| Agentic RAG | Iterative LLM-directed tool calling |
| Citation validation | Individual and grouped source IDs |
| Observability | Latency, token usage and tool traces |
| Experiment tracking | Structured JSON and CSV records |
| User interface | Streamlit |
| Automated testing | pytest |

## System Architecture

```mermaid
flowchart TD
    A[Streamlit User Interface] --> B[Analysis Mode Router]

    B --> C[Baseline LLM]
    B --> D[Standard RAG]
    B --> E[Hybrid RAG]
    B --> F[Cross-Encoder RAG]
    B --> G[Weighted Fusion RAG]
    B --> H[Regulatory Agent]

    D --> I[Dense Retrieval]
    E --> J[Hybrid Retrieval]
    F --> J
    G --> J

    H --> K[LLM Tool Calling]
    K --> L[EU MDR Search]
    K --> M[EU AI Act Search]

    L --> J
    M --> J

    I --> N[ChromaDB]
    J --> N
    J --> O[BM25 Search]

    F --> P[Neural Reranker]
    G --> P
    P --> Q[Weighted Rank Fusion]

    N --> R[Regulatory Evidence]
    O --> R
    P --> R
    Q --> R

    R --> S[Evidence-Grounded Generation]
    K --> S

    S --> T[Citation Validation]
    C --> U[Analysis Results]
    T --> U

    U --> V[Performance Metrics]
    U --> W[Experiment Logging]
    U --> X[Evidence and Agent Trace]
```

## Regulatory Knowledge Base

The initial knowledge base contains two official
European Union legislative documents.

| Document | PDF pages |
|---|---:|
| Regulation (EU) 2017/745 - EU MDR | 175 |
| Regulation (EU) 2024/1689 - EU AI Act | 144 |
| Total | 319 |

Initial indexing statistics:

- Regulatory documents: 2
- PDF pages: 319
- Indexed text passages: 1,337
- Chunk size: 1,200 characters
- Chunk overlap: 200 characters
- Embedding model: text-embedding-3-small
- Vector database: ChromaDB
- Vector similarity: cosine similarity

Official legislative sources:

- [EU MDR](https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32017R0745)
- [EU AI Act](https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32024R1689)

The knowledge base uses the originally published
legislative documents, not necessarily their latest
consolidated versions.

## Retrieval Architecture

### Standard RAG

Semantic search using OpenAI embeddings and ChromaDB
retrieves regulatory passages relevant to the question.

### Hybrid RAG

Dense semantic retrieval and BM25 keyword search are
combined using Reciprocal Rank Fusion (RRF).

The hybrid architecture supports both conceptual
similarity and exact regulatory terminology, including
article numbers, annexes and classification rules.

### Cross-Encoder RAG

A pretrained cross-encoder evaluates the relevance of
query-passage pairs retrieved by the hybrid system.

Model:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

The model runs locally on CPU.

### Weighted Fusion RAG

The weighted fusion method combines hybrid and neural
rankings using:

```
score = 0.70 / (60 + hybrid_rank)
      + 0.30 / (60 + neural_rank)
```

The 70/30 weighting was selected through exploratory
development experiments.

It is not claimed to be a globally optimal weighting.

## Agentic Regulatory Research

The regulatory agent uses model-directed tool calling
to investigate complex regulatory questions.

Available tools:

- `search_eu_mdr`
- `search_eu_ai_act`

The agent can:

1. Decompose a regulatory question into focused searches.
2. Select the appropriate regulatory search tool.
3. Retrieve evidence using hybrid retrieval.
4. Examine tool results and perform additional searches.
5. Deduplicate retrieved evidence.
6. Generate a consolidated regulatory assessment.
7. Validate cited source identifiers.

Execution safeguards include:

- Maximum of four regulatory tool calls.
- Maximum of five LLM requests.
- Regulatory framework restrictions.
- Tool name and query validation.
- Duplicate search detection.
- Evidence deduplication.
- Explicit handling of insufficient evidence.

The execution trace records actual tool calls, search
queries, retrieved source IDs and execution times.

It does not expose hidden model reasoning.

## Automated Evaluation

### Software Tests

All 14 focused automated tests passed in the
development environment.

| Test category | Passed |
|---|---:|
| Citation validation | 8/8 |
| Agent safeguards | 4/4 |
| Experiment records and exports | 2/2 |
| Total | 14/14 |

Observed execution time: 4.89 seconds.

Run the tests:

```bash
python -m pytest tests/test_medreg.py -v
```

### Regulatory Retrieval Benchmark

A five-question exploratory benchmark compared
standard dense retrieval with hybrid retrieval.

Evaluation configuration:

- Questions: 5
- Retrieval methods: 2
- Retrieved passages per question: 5
- Reference targets: predefined regulatory PDF pages
- Regulatory frameworks: EU MDR and EU AI Act

| Metric | Standard RAG | Hybrid RAG |
|---|---:|---:|
| Hit@1 | 0.60 | 0.80 |
| Hit@3 | 1.00 | 1.00 |
| Hit@5 | 1.00 | 1.00 |
| MRR@5 | 0.80 | 0.90 |
| Mean Target Recall@5 | 1.00 | 1.00 |
| Framework accuracy | 1.00 | 1.00 |
| Mean retrieval latency | 2.004 s | 2.167 s |
| Embedding tokens | 109 | 109 |

Hybrid retrieval improved Hit@1 by 20 percentage
points and MRR@5 by 12.5% relative to dense retrieval.

Both methods retrieved all predefined target pages
within the top five results.

The observed mean latency increased by approximately
8.1%, with identical embedding token consumption.

Run the benchmark:

```bash
python -m evaluations.benchmark_retrieval
```

Results:

`evaluations/retrieval_benchmark_results.json`

### Neural Reranking Investigation

Exploratory experiments identified a limitation of
general-purpose neural reranking in regulatory search.

For a complex MRI and CT diagnostic software question,
cross-encoder reranking displaced two important
regulatory target passages from the top five results.

Weighted rank fusion restored both target passages.

This motivated retaining Hybrid RAG as the default
rather than assuming neural reranking always improves
domain-specific retrieval.

### Agent Execution Demonstration

Example question:

> How do the EU MDR and EU AI Act apply to AI-based
> MRI diagnostic software that assists radiologists
> in making diagnostic decisions?

Observed command-line execution:

| Metric | Result |
|---|---:|
| LLM requests | 5 |
| Tool calls | 4 |
| Successful tool calls | 4 |
| Regulatory frameworks searched | 2 |
| Unique evidence passages | 16 |
| Total latency | 37.85 s |
| Retrieval time | 2.859 s |
| LLM generation time | 34.873 s |
| Input tokens | 13,576 |
| Output tokens | 1,711 |
| Embedding tokens | 139 |

A subsequent Streamlit execution successfully completed
four tool calls across both regulatory frameworks and
retrieved 15 unique evidence passages.

These results demonstrate functional agent execution,
not comprehensive legal accuracy.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| LLM integration | OpenAI Responses API |
| Embeddings | OpenAI Embeddings API |
| Vector database | ChromaDB |
| Keyword retrieval | rank-bm25 |
| Neural reranking | Sentence Transformers |
| Deep learning runtime | PyTorch |
| PDF processing | pypdf |
| User interface | Streamlit |
| Testing | pytest |
| Experiment storage | JSON and CSV |
| Version control | Git and GitHub |

## Project Structure

```
MedReg-AI/
├── data/
│   ├── EU_MDR.pdf
│   └── EU_AI_Act.pdf
├── evaluations/
│   ├── benchmark_retrieval.py
│   └── retrieval_benchmark_results.json
├── src/
│   ├── ingestion.py
│   ├── vector_store.py
│   ├── retrieval.py
│   ├── hybrid_retrieval.py
│   ├── reranker.py
│   ├── rank_fusion.py
│   ├── llm.py
│   ├── rag.py
│   ├── agent.py
│   └── experiment_logger.py
├── tests/
│   └── test_medreg.py
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

Additional exploratory benchmark scripts may be
included in the evaluations directory.

The local vector database and private experiment logs
are excluded from version control.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/memeagi/MedReg-AI.git
cd MedReg-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure API credentials

Create a local `.env` file using `.env.example`.

Configure:

```env
OPENAI_API_KEY=your_api_key
OPENAI_MODEL=your_supported_model
```

Select a model available to your API account that
supports the Responses API and function calling.

Never commit the actual `.env` file or API credentials.

### 5. Prepare the regulatory documents

Place the official English-language legislative PDFs
in the data directory using the following filenames:

```
data/EU_MDR.pdf
data/EU_AI_Act.pdf
```

The official source links are provided above.

### 6. Build the vector database

```bash
python -m src.vector_store
```

The indexing process uses the embedding API and may
incur API charges.

### 7. Launch the application

```bash
python -m streamlit run app.py
```

Open:

http://localhost:8501

## Using MedReg AI

1. Select an analysis mode.
2. Select EU MDR, EU AI Act or both frameworks.
3. Enter a regulatory research question.
4. Run the analysis.
5. Inspect the regulatory answer and retrieved evidence.
6. Inspect the agent trace when using Agentic RAG.
7. Review performance metrics.
8. Export the experiment as JSON or text.

Hybrid RAG is the recommended default.

Agentic RAG is intended for questions requiring
multi-step regulatory research.

## Experiment Tracking

Each experiment can record:

- Unique experiment identifier
- Timestamp and application version
- Regulatory question and selected framework
- Retrieval method and language model
- Retrieved regulatory evidence
- Citation identifier validation
- Retrieval and generation latency
- Input, output and embedding token usage
- Neural reranking and rank fusion metrics
- Agent tool calls and execution trace

Experiment records are stored locally.

## Security and Privacy

- API credentials are loaded from environment variables.
- The `.env` file is excluded from version control.
- The vector database is stored locally.
- Private experiment logs are excluded from Git.
- Agent tools are restricted to regulatory retrieval.
- Retrieved document text is treated as evidence,
  not executable instructions.

Questions and retrieved evidence are transmitted to
the configured OpenAI API.

Do not enter patient data, personal health information
or confidential commercial information.

## Limitations

MedReg AI is an experimental engineering prototype.

- The knowledge base is limited to two legislative
  documents.
- The documents are not necessarily the latest
  consolidated versions.
- The retrieval benchmark contains only five questions.
- Reference targets were selected from prior
  development experiments.
- Page-level matching does not establish exact
  passage-level relevance.
- Target recall is based on predefined reference
  pages rather than exhaustive relevance labels.
- Citation validation checks source identifiers,
  not factual entailment or legal correctness.
- Agent execution and generated answers may vary
  between runs.
- Latency measurements depend on API response times,
  local hardware and initialization overhead.
- The system has not undergone production-scale
  validation or independent regulatory assessment.

## Disclaimer

MedReg AI is an AI engineering portfolio project,
not a certified regulatory compliance product or
a substitute for professional legal advice.

Verify all conclusions against current official
legislation and qualified regulatory professionals.

## Author

**Michael Emeagi**

Biomedical and Electrical Engineer  
MSc Medical Engineering and eHealth  
MSc Financial Engineering  
BEng Electrical and Electronic Engineering

Vienna, Austria

Research interests:

- Applied artificial intelligence
- Medical imaging
- Retrieval-augmented generation
- Agentic AI systems
- Medical device regulatory intelligence
- Engineering verification and validation

GitHub: https://github.com/memeagi
