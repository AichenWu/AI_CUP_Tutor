# AI CUP Tutor — Hybrid V3

A local AI teaching assistant for the AI CUP 2026 Solar Panel Defect Detection competition.

Built with **Streamlit, Ollama, Qwen2.5-3B, and TF-IDF RAG**.

## Features

- **RAG Knowledge Base:** Retrieves AI CUP competition information using TF-IDF and cosine similarity.
- **Three-Level Hints:** Provides progressively more specific guidance without directly giving complete solutions.
- **Hybrid Hint Planner:** Pre-generates three connected hint levels for each student question, allowing faster transitions when clicking More Hints.
- **Output Check:** Detects excessive code and function/class definitions, with retry and fallback mechanisms.
- **Conversation Logging:** Saves questions, responses, hint levels, AI CUP stages, retrieved passages, and response times in JSONL format.
- **Streamlit Interface:** Supports RAG settings, hint navigation, and retrieval result inspection.

## Requirements

- Python 3.10 or later
- Ollama
- Qwen2.5 3B

## Installation

**1. Install Python dependencies**

```bash
pip install -r requirements.txt
```

**2. Download the Ollama model**

```bash
ollama pull qwen2.5:3b
```

**3. Run the application**

Make sure Ollama is running, then execute:

```bash
streamlit run app_hybrid_prompt_v3.py
```

## Project Files

| File | Description |
|---|---|
| `app_hybrid_prompt_v3.py` | Main Streamlit AI Tutor application |
| `aicup_notes.txt` | AI CUP RAG knowledge base |
| `test_hint_planner.py` | Hint Planner testing |
| `test_rag_retrieval.py` | RAG retrieval testing |
| `requirements.txt` | Python dependencies |

## How It Works

1. The student enters an AI CUP-related question and selects an AI CUP Stage.
2. TF-IDF RAG retrieves relevant knowledge passages.
3. The Hybrid Hint Planner generates three progressively detailed hints.
4. Output Check validates the generated responses.
5. The system displays Level 1 first. The student can click **More Hints** to view Levels 2 and 3.
6. Conversation information is automatically recorded.

## Current Limitations

- RAG uses TF-IDF rather than embedding-based semantic retrieval.
- Hint levels are advanced manually using the More Hints button.
- Output Check is primarily rule-based and does not fully evaluate answer semantics.
- Model responses may vary in accuracy and relevance.