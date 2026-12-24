# LLM Tool Calling Agent – Order Tracking

## Project Overview

This project demonstrates an AI-powered order tracking assistant built using Python and the Groq API.

The agent understands user questions, identifies when an order lookup is required, calls a Python function to retrieve order details, and generates a natural-language response.

## Features

- AI-powered order tracking.
- LLM function/tool calling.
- Python-based order lookup.
- Handles unknown order IDs.
- Displays tool calls and results.

## Technologies Used

- Python
- Groq API
- LLM: GPT-OSS 120B
- JSON
- python-dotenv

## How It Works

1. The user enters an order-related question.
2. The LLM identifies the required tool.
3. The Python function `lookup_order_status()` retrieves the order details.
4. The tool result is sent back to the LLM.
5. The AI generates the final response.

## Installation and Setup

1. Clone the repository:

   `git clone https://github.com/monishanaresh12-png/llm-tool-calling-agent.git`

2. Navigate into the project:

   `cd llm-tool-calling-agent`

3. Install dependencies:

   `pip install -r requirements.txt`

4. Create a `.env` file in the project directory and add your Groq API key:

   `GROQ_API_KEY=your_api_key_here`

5. Run the application:

   `python main.py`

## Sample Order IDs

- A123
- A124
- A125
- A126
- A127
- A128

## Learning Outcomes

- Understanding LLM tool calling.
- Connecting an LLM with Python functions.
- Working with API responses and JSON.
- Building a basic AI agent workflow.

## Author

Monisha E N

B.Tech Information Technology