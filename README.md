# TicketPilot – AI Support Ticket Triage Agent

## Overview

TicketPilot is an AI-powered customer support ticket triage agent built using Python, Groq LLM, tool calling, and Retrieval-Augmented Generation (RAG).

It processes customer support tickets, classifies issues, retrieves order information, checks preliminary refund eligibility, and searches company policy documents to generate accurate customer replies.

## Features

- Automatic ticket classification:
  - Billing
  - Shipping
  - Bug
  - Other
- Order status lookup
- Preliminary refund eligibility checking
- Policy document retrieval using RAG
- Semantic search using vector embeddings
- Cosine similarity-based document retrieval
- Embedding cache using JSON
- Source and chunk citations in generated replies
- Multi-turn tool-calling loop
- Five-round tool-call safety limit
- Missing-policy handling to reduce unsupported answers

## Technologies Used

- Python
- Groq API
- `openai/gpt-oss-120b`
- FastEmbed
- NumPy
- JSON
- Python-dotenv

## Project Structure

```text
llm-tool-calling-agent/
│
├── main.py
├── knowledge_base.py
├── tickets.json
├── refund_policy.txt
├── return_policy.txt
├── shipping_policy.txt
├── cancellation_policy.txt
├── escalation_policy.txt
├── embedding_cache.json
├── .env
├── .gitignore
└── README.md
```

## How RAG Works

1. Company policy documents are loaded from text files.
2. Documents are split into smaller chunks.
3. FastEmbed generates vector embeddings for each chunk.
4. Embeddings are cached using SHA-256 chunk hashes.
5. A customer ticket generates a policy search query.
6. Cosine similarity identifies relevant policy chunks.
7. The LLM uses retrieved policy information to draft a response.
8. Replies cite the source document and chunk ID.

## Installation

Install the required packages:

```bash
pip install groq python-dotenv fastembed numpy
```

## Configuration

Create a `.env` file in the project directory:

```text
GROQ_API_KEY=your_groq_api_key
```

Never upload your API key to GitHub.

## Run the Project

Build and test the knowledge base:

```bash
python knowledge_base.py
```

Run the support agent:

```bash
python main.py
```

## Policy Documents

The knowledge base includes:

- Refund policy
- Return policy
- Shipping policy
- Cancellation policy
- Escalation policy

## Safety and Reliability

- The agent uses retrieved policy information instead of inventing company rules.
- Missing policy information is reported as unconfirmed.
- Refund eligibility is not treated as refund approval.
- The agent does not claim to have performed actions that its tools cannot perform.
- Tool calls are limited to five rounds per ticket.

## Project Status

Developed as part of an AI Engineer internship assignment.

**Week 3: RAG-based policy retrieval integrated with the multi-tool support agent.**
