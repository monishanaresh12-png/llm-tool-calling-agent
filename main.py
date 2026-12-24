
import os
import json
from pathlib import Path

from groq import Groq
from dotenv import load_dotenv


# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

client = Groq(api_key=api_key)

MODEL = "openai/gpt-oss-120b"
MAX_TOOL_ROUNDS = 5


# ==========================================
# SAMPLE ORDER DATABASE
# ==========================================

orders = {
    "A123": {"status": "Shipped", "delivery": "26 December"},
    "A124": {"status": "Processing", "delivery": "28 December"},
    "A125": {"status": "Delivered", "delivery": "22 December"},
    "A126": {"status": "Out for delivery", "delivery": "24 December"},
    "A127": {"status": "Cancelled", "delivery": "N/A"},
    "A128": {"status": "Packed", "delivery": "27 December"},
}


# ==========================================
# TOOL 1: LOOKUP ORDER STATUS
# ==========================================

def lookup_order_status(order_id: str) -> dict:

    if order_id not in orders:
        return {
            "order_id": order_id,
            "status": "Not found",
            "delivery": "Unknown"
        }

    return {
        "order_id": order_id,
        "status": orders[order_id]["status"],
        "delivery": orders[order_id]["delivery"]
    }


# ==========================================
# TOOL 2: CLASSIFY TICKET CATEGORY
# ==========================================

def classify_ticket_category(text: str) -> str:

    text = text.lower()

    # Bug-related keywords
    bug_keywords = [
        "crash", "bug", "error", "login",
        "not working", "unable to log",
        "application", "website problem"
    ]

    # Shipping-related keywords
    shipping_keywords = [
        "delivery", "shipping", "package",
        "tracking", "address", "shipment",
        "not arrived", "where is my order"
    ]

    # Billing-related keywords
    billing_keywords = [
        "refund", "payment", "charged",
        "billing", "money", "transaction",
        "duplicate charge", "double charged"
    ]

    if any(word in text for word in bug_keywords):
        return "bug"

    elif any(word in text for word in shipping_keywords):
        return "shipping"

    elif any(word in text for word in billing_keywords):
        return "billing"

    else:
        # Includes cancellation and general product questions
        return "other"


# ==========================================
# TOOL 3: CHECK REFUND ELIGIBILITY
# ==========================================

def check_refund_eligibility(order_id: str) -> dict:

    if order_id not in orders:
        return {
            "order_id": order_id,
            "eligible": False,
            "reason": "Order not found"
        }

    order_status = orders[order_id]["status"]

    if order_status == "Delivered":
        return {
            "order_id": order_id,
            "eligible": True,
            "reason": "Delivered order qualifies under the demo refund policy"
        }

    return {
        "order_id": order_id,
        "eligible": False,
        "reason": (
            f"Order status is {order_status}. "
            "Only delivered orders qualify under the demo policy."
        )
    }


# ==========================================
# TOOL DEFINITIONS
# ==========================================

tools = [

    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Check the status and expected delivery date of an order.",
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
    },

    {
        "type": "function",
        "function": {
            "name": "classify_ticket_category",
            "description": (
                "Classify a support ticket into exactly one category: "
                "billing, shipping, bug, or other. "
                "Cancellation requests and general product questions "
                "belong to other."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Ticket subject and message"
                    }
                },
                "required": ["text"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "check_refund_eligibility",
            "description": (
                "Check whether an order qualifies under the demo refund policy. "
                "Use this for new refund or return eligibility requests, "
                "not for checking whether an already-approved refund was paid."
            ),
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
# TOOL EXECUTION
# ==========================================

def execute_tool(function_name: str, arguments: dict):

    if function_name == "lookup_order_status":
        return lookup_order_status(**arguments)

    elif function_name == "classify_ticket_category":
        return classify_ticket_category(**arguments)

    elif function_name == "check_refund_eligibility":
        return check_refund_eligibility(**arguments)

    else:
        return {"error": "Unknown tool requested"}


# ==========================================
# SYSTEM PROMPT
# ==========================================

system_prompt = """
You are TicketPilot, an AI customer support ticket triage agent.

YOUR RESPONSIBILITIES:

1. Classify every ticket using classify_ticket_category.
2. Use the available tools when relevant.
3. Check order status when a ticket concerns an order and an order ID is available.
4. For a new refund or return eligibility request:
   - First check the order status.
   - Then check refund eligibility.
5. For an already-approved refund that has not arrived:
   - Do not assume why the payment is delayed.
   - Order lookup cannot confirm whether money was transferred.
   - Explain that the available tools cannot verify the payment status.
6. For shipping tickets, check the order status if an order ID is available.
7. If an order ID is missing, do not invent one.

IMPORTANT SAFETY RULES:

- Never invent product details, warranty periods, prices, or available colours.
- If product information is unavailable, politely ask the customer for more details.
- Never claim that a cancellation is impossible unless a verified policy or tool confirms it.
- Never claim that a refund has been processed.
- Refund eligibility does not mean a refund has been processed.
- Never invent reasons for payment or order problems.
- Do not claim to have changed an address or cancelled an order.
- Use only information returned by tools or provided in the ticket.
- If information is unavailable, clearly explain the limitation.

CATEGORY RULES:

- billing: payment, charges, refunds and transactions.
- shipping: delivery, tracking, packages and shipping addresses.
- bug: application crashes, login problems and technical errors.
- other: cancellations, product information and general questions.

FINAL RESPONSE:

Provide:
1. The ticket category.
2. A polite, professional customer reply.
3. Only verified information.
"""


# ==========================================
# MULTI-TOOL AGENT
# ==========================================

def run_agent(ticket):

    print("\n" + "=" * 55)
    print(f"PROCESSING TICKET: {ticket['ticket_id']}")
    print("=" * 55)

    ticket_text = f"""
Subject: {ticket['subject']}
Message: {ticket['body']}
Customer Email: {ticket['customer_email']}
Order ID: {ticket.get('order_id') or 'Not provided'}
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": ticket_text
        }
    ]

    tools_called = []
    total_rounds = 0
    final_answer = None

    # --------------------------------------
    # MULTI-TURN TOOL CALLING LOOP
    # --------------------------------------

    for round_number in range(1, MAX_TOOL_ROUNDS + 1):

        print(f"\n--- TOOL ROUND {round_number} ---")

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

        response_message = response.choices[0].message

        # No more tool calls: get final answer
        if not response_message.tool_calls:

            final_answer = response_message.content
            break

        total_rounds += 1

        messages.append(
            response_message.model_dump(exclude_none=True)
        )

        # Execute every tool requested in this response
        for tool_call in response_message.tool_calls:

            function_name = tool_call.function.name

            arguments = json.loads(
                tool_call.function.arguments
            )

            print(f"\nTOOL CALLED: {function_name}")
            print(f"ARGUMENTS: {arguments}")

            result = execute_tool(
                function_name,
                arguments
            )

            print(f"TOOL RESULT: {result}")

            tools_called.append(function_name)

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(
                    result,
                    ensure_ascii=False
                )
            })

    # --------------------------------------
    # SAFETY CAP
    # --------------------------------------

    if final_answer is None:

        print("\nWARNING: Maximum tool-call rounds reached!")
        print("Generating final response without additional tools.")

        messages.append({
            "role": "user",
            "content": (
                "The tool-call limit has been reached. "
                "Do not request any more tools. "
                "Provide the best possible response using only "
                "the information already available. "
                "Clearly mention any missing information."
            )
        })

        final_response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tool_choice="none"
        )

        final_answer = final_response.choices[0].message.content

    # --------------------------------------
    # PRINT TICKET SUMMARY
    # --------------------------------------

    print("\n" + "-" * 55)
    print(f"TICKET SUMMARY: {ticket['ticket_id']}")
    print("-" * 55)

    print(f"Customer: {ticket['customer_email']}")

    print("\nTools Called:")

    if tools_called:
        for tool_name in tools_called:
            print(f"- {tool_name}")
    else:
        print("No tools called.")

    print(f"\nTool Rounds: {total_rounds}")

    print("\nFINAL CATEGORY AND DRAFT REPLY:")
    print(final_answer)

    print("=" * 55)


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print("\n" + "=" * 45)
    print("       TICKETPILOT SUPPORT AGENT")
    print("=" * 45)

    tickets_file = Path(__file__).with_name("tickets.json")

    if not tickets_file.exists():
        raise FileNotFoundError("tickets.json was not found.")

    with open(tickets_file, "r", encoding="utf-8") as file:
        tickets = json.load(file)

    total_tickets = len(tickets)

    for ticket in tickets:
        run_agent(ticket)

    print("\n" + "=" * 45)
    print("        ALL TICKETS PROCESSED")
    print("=" * 45)

    print(f"Total Tickets: {total_tickets}")
    print("\nTicket processing completed.")


# ==========================================
# START PROGRAM
# ==========================================

if __name__ == "__main__":
    main()
