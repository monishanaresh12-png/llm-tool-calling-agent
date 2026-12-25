
# TicketPilot – AI Customer Support Triage Agent

An AI-powered customer support agent built using Python, Groq LLMs, tool calling, Retrieval-Augmented Generation (RAG), and FastAPI.

Developed as part of an AI Engineer internship assignment.

## Project Overview

TicketPilot automates the initial analysis of customer support tickets.

It can:
- Classify tickets into billing, shipping, bug, or other categories.
- Retrieve order status from a sample order database.
- Check preliminary refund eligibility.
- Search company policy documents using RAG.
- Generate customer support replies using an LLM.
- Expose ticket triage through a REST API.
- Escalate uncertain or policy-related requests when required policy retrieval is missing.
- Log API requests for monitoring.

## Technologies Used

- Python
- Groq API
- OpenAI-compatible tool calling
- FastAPI
- Uvicorn
- FastEmbed
- Sentence Transformers
- NumPy
- JSON
- Pydantic

## Project Structure

```text
llm-tool-calling-agent/
│
├── main.py
├── api.py
├── knowledge_base.py
├── evaluate.py
├── tickets.json
├── eval_tickets.json
│
├── refund_policy.txt
├── return_policy.txt
├── shipping_policy.txt
├── cancellation_policy.txt
├── escalation_policy.txt
│
├── embedding_cache.json
├── triage.log
├── .env
├── .gitignore
└── README.md
```

Note: `.env` and runtime logs should not be committed to GitHub.

## Development Progress

### Week 1 – Basic LLM Agent

- Integrated Groq API.
- Implemented basic order lookup.
- Built a simple tool-calling workflow.

### Week 2 – Multi-Tool Support Agent

- Added ticket classification.
- Implemented order status lookup.
- Added preliminary refund eligibility checking.
- Developed a multi-turn tool-calling loop.
- Added a maximum tool-call safety limit.

### Week 3 – RAG Policy Retrieval

- Created five company policy documents.
- Implemented text chunking.
- Generated embeddings using FastEmbed.
- Added a JSON embedding cache.
- Implemented cosine similarity search.
- Integrated policy retrieval into the support agent.
- Added policy source references to generated replies.

### Week 4 – API, Evaluation and Guardrails

- Created a REST API using FastAPI.
- Implemented the `POST /triage` endpoint.
- Added input validation.
- Added error handling.
- Created an 11-ticket evaluation dataset.
- Implemented category and policy retrieval evaluation.
- Improved classification priority for overlapping intents.
- Added escalation guardrails.
- Implemented request logging.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/monishanaresh12-png/llm-tool-calling-agent.git

cd llm-tool-calling-agent
```

### 2. Install dependencies

```bash
python -m pip install groq python-dotenv fastembed numpy fastapi uvicorn
```

### 3. Configure the API key

Create a `.env` file in the project directory.

```env
GROQ_API_KEY=your_groq_api_key
```

Never upload your API key to GitHub.

## Running the Agent

Run the command:

```bash
python main.py
```

The agent loads sample tickets, calls the required tools, retrieves relevant policies, and generates customer replies.

## Running the API

Start the FastAPI server:

```bash
python -m uvicorn api:app --reload
```

The API runs locally at:

```text
http://127.0.0.1:8000
```

### API Documentation

Open:

```text
http://127.0.0.1:8000/docs
```

### POST /triage

Example request:

```json
{
  "ticket_id": "TEST001",
  "subject": "Where is my order?",
  "body": "My order A123 has not arrived. Please check the delivery status.",
  "order_id": "A123",
  "customer_email": "customer@example.com"
}
```

The endpoint returns:
- Ticket ID
- Predicted category
- Drafted customer reply
- Tools used
- Policy sources
- Processing outcome

## Evaluation

The evaluation dataset is stored in:

```text
eval_tickets.json
```

It contains 11 sample support tickets covering different categories and policy topics.

Run the evaluation:

```bash
python evaluate.py
```

The evaluation checks:
- Ticket classification accuracy.
- Policy retrieval results.
- Individual test pass/fail status.
- Overall evaluation accuracy.

The evaluation script tests classification and policy retrieval locally. It does not measure the quality of every LLM-generated response.

## Guardrails

TicketPilot includes several safety measures:

- Rejects empty ticket subjects and messages.
- Handles API and agent errors.
- Uses a maximum tool-call limit.
- Avoids inventing unavailable company policies.
- Does not claim that refunds have been approved.
- Escalates tickets when the classification is uncertain or required policy retrieval is missing.

The current classification confidence check is a simple heuristic, not a calibrated probability score.

## Logging

API request information is recorded in:

```text
triage.log
```

The log includes:
- Ticket ID
- Predicted category
- Tools called
- Timestamp

Runtime logs are excluded from Git tracking.

## Current Limitations

- Uses a sample order database rather than a live commerce platform.
- Uses a limited collection of company policy documents.
- Classification relies on keyword-based rules.
- The escalation mechanism identifies cases for human review but does not contact a human support team.
- Generated replies depend on the LLM and retrieved information.
- The evaluation dataset is small and requires further expansion.

## Future Improvements

- Add a human support dashboard.
- Improve classification using a trained model.
- Add confidence scoring.
- Integrate a real order management system.
- Expand the policy knowledge base.
- Add batch ticket processing.
- Deploy the API to a cloud platform.

## Author

**Monisha E N**

B.Tech Information Technology  
Sathyabama Institute of Science and Technology

GitHub: https://github.com/monishanaresh12-png

---

Developed as part of an AI Engineer internship assignment.
