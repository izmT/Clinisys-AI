# Clinisys_AI – Hybrid RAG System with Knowledge Graph and Local LLM

## Project Overview

Clinisys_AI is a mini-project that prototypes an AI-driven assistant for clinical laboratory workflows.  
The system helps answer questions about clients, laboratory tests, technicians, and priorities by combining:

- semantic document retrieval (RAG),
- deterministic reasoning using a Knowledge Graph,
- and optional natural language generation using a local Large Language Model (LLM).

The project focuses on reliable and explainable AI, avoiding hallucinations by validating all answers against structured knowledge.

This project is intended as a proof of concept and does not perform medical diagnosis or decision-making.



## Objectives

The main objectives of this project are to:

- Demonstrate how ***Retrieval-Augmented Generation (RAG)*** can be applied to laboratory documentation.
- Model laboratory entities (Clients, Tests, Technicians) using a ***Knowledge Graph***.
- Combine symbolic reasoning (KG) with semantic search (FAISS).
- Integrate a ***local open-source LLM*** (via Ollama) for natural language understanding and answer generation.
- Ensure traceability and correctness of answers through explicit validation layers.



## Key Features

### 1. Semantic Document Retrieval (RAG)

- Laboratory data (clients, tests, protocols, technicians) are stored as text documents.
- Documents are chunked, embedded using sentence-transformers, and indexed with FAISS.
- Relevant text passages are retrieved automatically based on the user query.

### 2. Knowledge Graph Reasoning 

- A Knowledge Graph models explicit relationships:
  - Client => requires_test => Test
  - Client => assigned_to => Technician
  - Technician => can_perform => Test
- The graph is built using NetworkX and exported to GraphML and JSON.
- All factual answers are computed deterministically from the graph.

### 3. Hybrid RAG Architecture

- FAISS is used for context retrieval and citation.
- The Knowledge Graph is used for decision-making and validation.
- This separation prevents the model from inventing facts.

In this project, RAG is implemented as a hybrid pipeline where retrieval provides context, the Knowledge Graph provides factual validation, and the LLM is used exclusively for language generation.


### 4. Local LLM Integration (Ollama)

A local LLM (***Llama 3 via Ollama***) is optionally used to:

- classify the user intent (auto-routing),
- reformulate validated answers in natural language.

The LLM:
- does not access the Knowledge Graph directly,
- does not invent facts,
- only rewrites answers in natural language based on verified data.


### 5. Structured and LLM Answer Modes

The system supports two answer modes:

- Structured mode: fully deterministic, rule-based output.
- LLM mode: natural language response generated from verified facts.

In both cases, document sources used during retrieval are explicitly listed.



## Project Structure


Clinisys_AI/
|--- data/                 # Raw text data (clients, tests, technicians, protocols)
|--- embeddings/           # FAISS vector index
|--- knowledge_graph/      # Knowledge Graph (GraphML + JSON)
|--- scripts/              # RAG, retrieval and KG reasoning scripts
|--- notebooks/            # Exploratory notebooks 
|--- README.md



## Environment Setup

This project provides two installation options.

### Option 1 – Conda (recommended)


```bash
conda env create -f environment.yml
conda activate clinisys_ai
```

### Option 2 – pip

```bash
pip install -r requirements.txt
```

## Running the Project

1. Build the embeddings (FAISS index)
```bash
python scripts/build_embeddings.py
```

2. Build the Knowledge Graph
```bash
python knowledge_graph/build_kg.py
```

3. Run semantic search only
```bash
python scripts/semantic_search.py "Which tests does ClientA need?"
```

4. Run the hybrid RAG pipeline (structured mode)
```bash
python scripts/rag_hybrid.py "Which tests does ClientA need?"
```

5. Run the hybrid RAG pipeline (LLM mode)

Make sure Ollama is running first:
```bash
ollama serve
```

Then:
```bash
python scripts/rag_hybrid.py "Which tests does ClientA need?" --mode llm --model llama3
```

# Example Questions to put on  :

```bash
Which tests does ClientA need?
```
```bash
Who is the technician assigned to ClientB?
```
```bash
Which clients have high priority?
```
```bash
Who can perform COVID PCR Test?
```

