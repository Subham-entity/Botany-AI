# Botany.AI — Autonomous Botanical Intelligence Agent

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Google Gemini](https://img.shields.io/badge/Google%20GenAI-Gemini%202.5%20Flash-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.58.0-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS%20CPU-00599C?style=for-the-badge&logo=cplusplus&logoColor=white)](https://github.com/facebookresearch/faiss)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

> An end-to-end, production-grade **Autonomous Botanical Intelligence Agent** combining **multimodal computer vision**, in-memory **Retrieval-Augmented Generation (RAG)** via vector similarity search, **context-aware conversational query reformulation**, and **autonomous geospatial tool execution**.

---

## Executive Overview

General-purpose Large Language Models (LLMs) frequently hallucinate domain-critical agronomic parameters (e.g., soil pH tolerances, photoperiod exposure, watering intervals) and suffer from context drift. **Botany.AI** solves this by establishing a domain-restricted, grounded agent architecture:

1. **Deterministic Guardrails & Persona Enforcement:** Intercepts off-topic queries (code, finance, medical advice) prior to inference using a multi-stage defense layer.
2. **Dense Vector Retrieval (RAG):** Ingests domain-specific botanical literature, embedding documents via `gemini-embedding-001` and indexing them in an in-memory `faiss-cpu` $L_2$ Euclidean vector store.
3. **Anaphora Resolution & Conversational Query Rewriting:** Implements a zero-shot, deterministic (`temperature=0.0`) query reformulation step that analyzes conversation history to resolve pronouns ("it", "this") into explicit botanical search queries before hitting the vector index.
4. **Multimodal Pathology & Species Identification:** Leverages `gemini-2.5-flash` paired with `Pillow` to inspect high-resolution leaf and plant imagery, diagnosing chlorosis, necrosis, and pest infestation vectors.
5. **Autonomous Geospatial Routing (Function Calling):** Features dynamic schema-driven tool execution, querying the Serper Places API to route gardeners to verified local nurseries, garden centers, and seed suppliers with live Google Maps data.

---

## System Architecture

```
                                    +-----------------------------------------+
                                    |             USER INTERACTION            |
                                    |  • Streamlit Web UI (app_streamlit.py)  |
                                    |  • Terminal CLI REPL (app.py)           |
                                    +--------------------+--------------------+
                                                         |
                                                         v
                                    +-----------------------------------------+
                                    |        SECURITY & GUARDRAIL LAYER       |
                                    |  • Topic Denylist Intercept             |
                                    |  • Character Length Bounds (< 2000)     |
                                    +--------------------+--------------------+
                                                         |
                                 +-----------------------+-----------------------+
                                 | Allowed (Text Only)                           | Allowed (Multimodal)
                                 v                                               v
+--------------------------------------------------+          +--------------------------------------+
|            QUERY REWRITING PIPELINE              |          |           VISION PIPELINE            |
|  gemini-2.5-flash (temperature=0.0)              |          |  PIL.Image decoding & validation     |
|  Resolves: "How often do I water it?" ->         |          |  Bypasses text RAG to prevent        |
|            "Basil watering frequency schedule"   |          |  context contamination               |
+------------------------+-------------------------+          +------------------+-------------------+
                         |                                                       |
                         v                                                       |
+--------------------------------------------------+                             |
|                  RAG SUBSYSTEM                   |                             |
|  • Model: gemini-embedding-001                   |                             |
|  • Vector Store: FAISS IndexFlatL2 (Top-2)       |                             |
|  • Corpus: gardening_data.txt                    |                             |
|  • Injects: [Verified Botanical Context]         |                             |
+------------------------+-------------------------+                             |
                         |                                                       |
                         +---------------------------+---------------------------+
                                                     |
                                                     v
                                    +-----------------------------------------+
                                    |         GEMINI 2.5 FLASH RUNTIME        |
                                    |  • Botany.AI System Persona (temp=0.3)  |
                                    |  • Multi-turn Stateful Memory           |
                                    |  • Autonomous Tool Calling Engine       |
                                    +--------------------+--------------------+
                                                         |
                                 +-----------------------+-----------------------+
                                 | Direct Answer                                 | Tool Invocation Needed
                                 v                                               v
+--------------------------------------------------+          +--------------------------------------+
|                  RESPONSE OUTPUT                 |          |          GEOSPATIAL TOOL USE         |
|  • Markdown rendering with custom avatars        |          |  search_local_nurseries(location)    |
|  • HTTP 429 Quota Exhaustion detection & HTML    |          |  • HTTP POST https://serper.dev/places
|    alert banner fallback                         |          |  • Extracts Top-3 Verified Stores    |
+--------------------------------------------------+          +--------------------------------------+
```

---

## Key Engineering Highlights

### 1. Zero-Temperature Anaphora Resolution
In multi-turn dialogues, queries like *"Does it tolerate full shade?"* break traditional vector retrieval because the entity name is missing. Botany.AI intercepts conversational context and executes an isolated query reformulation turn against `gemini-2.5-flash` at `temperature=0.0` to reconstruct dense, entity-explicit queries.

### 2. High-Efficiency In-Memory Vector Search
Rather than relying on heavyweight external vector databases for localized knowledge bases, the system compiles paragraphs into a lightweight, high-performance in-memory `faiss.IndexFlatL2` matrix using 768-dimensional embeddings generated by `gemini-embedding-001`.

### 3. Native Agentic Tool Calling
Tools are defined directly as idiomatic Python functions with type annotations and docstrings (`skills/search_skill.py`). The Google GenAI SDK automatically translates these into OpenAPI function schemas, allowing the model to autonomously emit function calls with extracted location arguments.

### 4. Resilient Error Handling & Quota Awareness
- **Exponential Backoff:** Implements an exponential backoff retry loop (`debug_memory.py`) absorbing transient HTTP `503 Service Unavailable` spikes from upstream AI clusters.
- **Quota Intercept:** The Streamlit frontend intercepts HTTP `429` / `RESOURCE_EXHAUSTED` responses and renders a styled diagnostic card rather than crashing the UI thread.

---

## Repository Structure

```
garden-partner-agent/
├── .devcontainer/
│   └── devcontainer.json        # Reproducible VS Code / Codespaces container setup
├── .streamlit/
│   └── config.toml              # Botanical color palette (#2E7D32) and dark theme configuration
├── skills/
│   ├── identification_skill.py  # Computer vision payload packaging and validation (Pillow)
│   └── search_skill.py          # Serper Places API live geospatial search tool
├── .env.example                 # Template for required environment variables
├── .gitignore                   # Production-grade gitignore (secrets, venv, caches)
├── app.py                       # CLI interactive REPL with query rewriter & guardrails
├── app_streamlit.py             # Streamlit graphical web application entry point
├── config.py                    # Agent system instructions, persona, and generation config
├── debug_memory.py              # Diagnostic script verifying SDK multi-turn memory & retries
├── gardening_data.txt           # Verified botanical ground-truth corpus for RAG vectorization
├── project-explanation.md       # 30KB+ comprehensive technical reference guide
├── rag_engine.py                # Embedding generator, FAISS vector indexing, and retriever
└── requirements_file.txt        # Pinned production dependencies
```

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Generative LLM & Vision** | Google Gemini 2.5 Flash (`gemini-2.5-flash`) via `google-genai` SDK |
| **Embeddings & Vector Store** | `gemini-embedding-001`, `faiss-cpu` (IndexFlatL2), `numpy` |
| **Frontend & Visualization** | `streamlit` (v1.58.0), Custom CSS theming |
| **Image Processing** | `Pillow (PIL)` |
| **External Integrations** | Serper Google Places REST API (`requests`) |
| **Configuration & Secrets** | `python-dotenv`, `st.secrets` |
| **Containerization** | Microsoft Dev Containers (`python:1-3.11-bookworm`) |

---

## Quickstart Guide

### 1. Prerequisites
- **Python 3.10 or 3.11** installed.
- A **Google Gemini API Key** ([Google AI Studio](https://aistudio.google.com/)).
- *(Optional)* A **Serper API Key** ([Serper.dev](https://serper.dev/)) for live nursery routing.

### 2. Installation
```bash
# Clone repository
git clone https://github.com/your-username/garden-partner-agent.git
cd garden-partner-agent

# Create and activate virtual environment
python -m venv venv

# On Linux/macOS:
source venv/bin/activate
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# Install pinned dependencies
pip install -r requirements_file.txt
```

### 3. Environment Configuration
Create a `.env` file in the project root:
```env
GEMINI_API_KEY="your_gemini_api_key_here"
SERPER_API_KEY="your_serper_api_key_here"  # Optional: For nursery search
```

---

## Running the Application

### Option A: Streamlit Graphical Web UI (Recommended)
Launch the interactive web application:
```bash
streamlit run app_streamlit.py
```
Open **`http://localhost:8501`** in your browser.
- **Text Chat:** Inquire about companion planting, watering intervals, or soil composition.
- **Vision Upload:** Use the sidebar file uploader (`.jpg`, `.jpeg`, `.png`) to identify plant species or analyze diseased foliage.
- **Reset Chat:** Click **➕ New Chat** to flush conversational state and start a fresh session.

### Option B: Terminal CLI Companion
Launch the terminal conversational loop:
```bash
python app.py
```
- Standard chat: Type questions directly into the prompt.
- Multimodal analysis syntax:
  ```text
  You: IMAGE: assets/sick_leaf.jpg Why are the leaves turning yellow with brown spots?
  ```
- Exit: Type `exit` or `quit`.

### Option C: Memory & Retry Diagnostics
Verify conversational history persistence and exponential backoff behavior:
```bash
python debug_memory.py
```

---


