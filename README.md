# LLM Tool-Calling Support Ticket Agent

A Python-based AI support agent built using Groq and an LLM. It processes customer support tickets, classifies their categories, checks order statuses, and evaluates refund eligibility using multiple tools.

## Features

- Classifies tickets into Billing, Shipping, Bug, and Other.
- Checks order delivery status.
- Checks refund eligibility using a demo policy.
- Supports multiple tool calls across conversation rounds.
- Includes a maximum tool-call round limit for safety.
- Generates customer support replies.
- Processes multiple tickets from a JSON file.

## Technologies Used

- Python
- Groq API
- LLM: openai/gpt-oss-120b
- JSON
- python-dotenv

## Project Structure

```text
llm-tool-calling-agent/
├── main.py
├── tickets.json
├── .env
├── .gitignore
└── README.md
```

## Setup

1. Clone the repository.
2. Install dependencies:

```bash
pip install groq python-dotenv
```

3. Create a `.env` file and add your Groq API key:

```text
GROQ_API_KEY=your_api_key_here
```

4. Run the application:

```bash
python main.py
```

## Safety

The agent has a maximum of five tool-call rounds per ticket to prevent excessive tool execution.

Refund eligibility uses a fictional demonstration policy. It does not process actual refunds or access real customer accounts.

## Author

Monisha E N