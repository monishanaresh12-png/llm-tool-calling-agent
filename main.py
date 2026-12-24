
import os
import json
from pathlib import Path

from groq import Groq
from dotenv import load_dotenv


# ==========================================
# 1. LOAD API KEY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH)

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise ValueError(
        ".env file or GROQ_API_KEY not found. "
        "Check your API key and file location."
    )

client = Groq(api_key=API_KEY)

MODEL = "openai/gpt-oss-120b"


# ==========================================
# 2. ORDER DATABASE
# ==========================================

orders = {
    "A123": {"status": "Shipped", "delivery": "26 December"},
    "A124": {"status": "Processing", "delivery": "28 December"},
    "A125": {"status": "Delivered", "delivery": "22 December"},
    "A126": {"status": "Out for delivery", "delivery": "24 December"},
    "A127": {"status": "Cancelled", "delivery": "N/A"},
    "A128": {"status": "Packed", "delivery": "27 December"}
}


# ==========================================
# 3. PYTHON TOOL FUNCTION
# ==========================================

def lookup_order_status(order_id: str) -> dict:

    if order_id in orders:

        return {
            "order_id": order_id,
            **orders[order_id]
        }

    return {
        "order_id": order_id,
        "status": "Not found",
        "delivery": "Unknown"
    }


# ==========================================
# 4. TOOL SCHEMA
# ==========================================

tools = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Look up the current shipping status of an order by its ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The customer's order ID"
                    }
                },
                "required": ["order_id"]
            }
        }
    }
]


# ==========================================
# 5. AI AGENT
# ==========================================

def run_agent(user_question):

    messages = [
        {
            "role": "system",
            "content": (
                "You are an order tracking assistant. "
                "Always use lookup_order_status for order status questions. "
                "Never invent order information. "
                "Report unknown orders honestly."
            )
        },
        {
            "role": "user",
            "content": user_question
        }
    ]

    # STEP 1: SEND QUESTION TO MODEL

    print("\nConnecting to Groq...")

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools,
        tool_choice="auto"
    )

    # STEP 2: PRINT RAW RESPONSE

    print("\n========== RAW MODEL RESPONSE ==========")

    print(response.model_dump_json(indent=2))

    response_message = response.choices[0].message

    # STEP 3: CHECK TOOL CALL

    if response_message.tool_calls:

        messages.append(response_message)

        for tool_call in response_message.tool_calls:

            function_name = tool_call.function.name

            arguments = json.loads(
                tool_call.function.arguments
            )

            print("\n========== TOOL CALL ==========")

            print("Function:", function_name)
            print("Arguments:", arguments)

            # STEP 4: EXECUTE PYTHON FUNCTION

            if function_name == "lookup_order_status":

                result = lookup_order_status(
                    arguments["order_id"]
                )

            else:

                result = {
                    "error": "Unknown function"
                }

            print("\n========== TOOL RESULT ==========")

            print(json.dumps(result, indent=2))

            # STEP 5: SEND RESULT BACK TO MODEL

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": function_name,
                "content": json.dumps(result)
            })

        # STEP 6: GET FINAL AI RESPONSE

        final_response = client.chat.completions.create(
            model=MODEL,
            messages=messages
        )

        print("\n========== FINAL AI ANSWER ==========")

        print(
            final_response.choices[0].message.content
        )

    else:

        print("\nAI Response:")
        print(response_message.content)


# ==========================================
# 6. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    print("===================================")
    print("      AI ORDER TRACKING AGENT")
    print("===================================")

    question = input("\nAsk about your order: ")

    run_agent(question)
