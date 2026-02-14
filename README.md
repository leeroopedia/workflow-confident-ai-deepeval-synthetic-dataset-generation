# Synthetic Dataset Generation with DeepEval

> Generate synthetic evaluation datasets from documents, contexts, or existing test cases using DeepEval's Synthesizer and ConversationSimulator.

## Overview

### What is this?

This workflow automates the creation of evaluation test data for LLM applications. Instead of manually writing hundreds of test cases, it reads your documents (PDFs, text files, markdown), generates relevant questions from them, produces expected answers, and packages everything into a structured dataset ready for evaluation.

### Why use this?

Building high-quality evaluation datasets by hand is slow and limited in diversity. This workflow solves that by:

- Automatically generating question-answer pairs from your own documentation
- Applying evolution strategies (reasoning, comparison, hypothetical, etc.) to create diverse question types
- Filtering out low-quality generations before they reach your dataset
- Supporting multi-turn conversation simulation for chatbot evaluation

### When to use this?

Use this workflow when you:

- Are bootstrapping an evaluation suite for a new LLM application and have no test cases yet
- Have documentation or knowledge base content that should inform your test coverage
- Need to augment a small hand-curated dataset with synthetic variations
- Want to generate multi-turn conversational test scenarios for chatbot testing

**Example use cases:**

- Generate Q&A pairs from product documentation for a customer support chatbot evaluation
- Create diverse reasoning questions from technical specifications for a RAG system evaluation
- Simulate multi-turn conversations to test a conversational agent's coherence

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (set as `OPENAI_API_KEY` environment variable)
- Optional: A Confident AI API key for cloud dataset management (`deepeval login`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-confident-ai-deepeval-synthetic-dataset-generation.git
cd workflow-confident-ai-deepeval-synthetic-dataset-generation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Set your OpenAI API key
export OPENAI_API_KEY="sk-..."

# Generate a dataset from the included sample document
python scripts/generate_dataset.py --config config/default.yaml

# Preview the generated goldens
python scripts/preview_goldens.py output/<generated_file>.json
```

---

## Project Structure

```
workflow-confident-ai-deepeval-synthetic-dataset-generation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Pipeline configuration (model, chunking, export)
├── src/
│   ├── __init__.py
│   ├── generation/               # Golden generation from documents/contexts
│   │   ├── __init__.py
│   │   ├── synthesizer_factory.py  # Creates configured Synthesizer instances
│   │   └── golden_generator.py     # Document and context-based generation
│   ├── simulation/               # Multi-turn conversation simulation
│   │   ├── __init__.py
│   │   └── conversation.py         # ConversationSimulator wrapper
│   ├── export/                   # Dataset export and cloud push
│   │   ├── __init__.py
│   │   └── dataset_export.py       # Save to JSON/CSV/JSONL and push to Confident AI
│   └── utils/                    # Shared utilities
│       ├── __init__.py
│       └── config_loader.py        # YAML config loading and validation
├── scripts/
│   ├── generate_dataset.py       # Main entry point: generate goldens from docs
│   ├── simulate_conversations.py # Extend goldens into multi-turn conversations
│   └── preview_goldens.py        # Inspect generated dataset files
├── data/
│   └── sample_docs/
│       └── sample.txt            # Example document for testing the pipeline
└── tests/
    ├── __init__.py
    └── test_config_loader.py     # Config loading tests
```

**Why this structure?** This is a data generation pipeline, so the code is organized by pipeline stage: source preparation and generation (`generation/`), optional conversation simulation (`simulation/`), and output export (`export/`). Configuration is separated into `config/` with YAML files, and entry points live in `scripts/` so users can run specific stages independently.

---

## Configuration

All pipeline behavior is controlled through `config/default.yaml`. Create copies for different experiments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `synthesizer.model` | LLM model for generating Q&A pairs | `"gpt-4o"` |
| `synthesizer.async_mode` | Run generation asynchronously | `true` |
| `synthesizer.max_concurrent` | Max parallel generation tasks | `50` |
| `source.document_paths` | List of document file paths to process | `["data/sample_docs/sample.txt"]` |
| `generation.max_goldens_per_context` | Max goldens generated per context chunk | `2` |
| `generation.include_expected_output` | Whether to generate expected answers | `true` |
| `context_construction.chunk_size` | Token chunk size for document splitting | `1024` |
| `context_construction.chunk_overlap` | Token overlap between chunks | `0` |
| `filtration.synthetic_input_quality_threshold` | Minimum quality score for generated inputs | `0.5` |
| `evolution.num_evolutions` | Number of evolution rounds for diversity | `1` |
| `export.format` | Output file format (`json`, `csv`, `jsonl`) | `"json"` |
| `export.directory` | Output directory | `"output"` |
| `conversation.enabled` | Enable conversation simulation | `false` |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows five steps:

#### Step 1: Prepare Source Material

Place your documents in `data/sample_docs/` or any accessible directory. Supported formats: `.txt`, `.pdf`, `.docx`, `.md`.

Update `config/default.yaml`:

```yaml
source:
  document_paths:
    - "data/sample_docs/my_product_docs.txt"
    - "data/sample_docs/faq.pdf"
```

Alternatively, provide pre-chunked contexts directly:

```yaml
source:
  contexts:
    - ["First context chunk...", "Second context chunk..."]
    - ["Another context group..."]
```

#### Step 2: Configure the Synthesizer

Adjust the model, quality thresholds, and evolution settings:

```yaml
synthesizer:
  model: "gpt-4o-mini"  # Use a cheaper model for initial experiments
  cost_tracking: true

filtration:
  synthetic_input_quality_threshold: 0.7  # Higher quality bar

evolution:
  num_evolutions: 2  # More diverse questions
```

#### Step 3: Generate Goldens

```bash
python scripts/generate_dataset.py --config config/default.yaml
```

#### Step 4: Simulate Conversations (Optional)

```bash
python scripts/simulate_conversations.py \
  --config config/default.yaml \
  --goldens-file output/<generated_file>.json \
  --num-turns 5
```

Note: Edit the `_placeholder_chatbot` function in `scripts/simulate_conversations.py` to point to your actual chatbot.

#### Step 5: Review and Export

```bash
# Preview the dataset
python scripts/preview_goldens.py output/<generated_file>.json --limit 10

# Push to Confident AI (requires CONFIDENT_API_KEY)
python scripts/generate_dataset.py --config config/default.yaml --push-alias "my-eval-dataset"
```

### Advanced Options

```bash
# Override model from CLI
python scripts/generate_dataset.py --config config/default.yaml --model gpt-4o-mini

# Override document paths
python scripts/generate_dataset.py --config config/default.yaml --docs docs/file1.txt docs/file2.pdf

# Change output format
python scripts/generate_dataset.py --config config/default.yaml --output-format jsonl --output-dir results/

# Set max goldens per context
python scripts/generate_dataset.py --config config/default.yaml --max-goldens-per-context 5
```

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `OPENAI_API_KEY` | OpenAI API key for the synthesis LLM | Yes (if using OpenAI models) |
| `CONFIDENT_API_KEY` | Confident AI API key for cloud features | No (only for push/review) |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## References

- [DeepEval Documentation - Synthesizer](https://deepeval.com/docs/evaluation-datasets-synthetic-data)
- [DeepEval GitHub Repository](https://github.com/confident-ai/deepeval)
- [Confident AI Platform](https://confident-ai.com)

---

## License

MIT
