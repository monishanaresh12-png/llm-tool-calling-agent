
import os
import json
import time
from pathlib import Path

from groq import Groq, RateLimitError
from dotenv import load_dotenv

from knowledge_base import search_policy_docs


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).parent

load_dotenv(dotenv_path=BASE_DIR / ".env")

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

client = Groq(api_key=api_key)

MODEL = "openai/gpt-oss-120b"

MAX_TOOL_ROUNDS = 5
MAX_API_RETRIES = 3
MAX_POLICY_CHUNKS = 2
POLICY_SIMILARITY_THRESHOLD = 0.35


# ==========================================
# SAMPLE ORDER DATABASE
# ==========================================

orders = {
    "A123": {
        "status": "Shipped",
        "expected_delivery": "26 December 2026"
    },
    "A124": {
        "status": "Processing",
        "expected_delivery": "28 December 2026"
    },
    "A125": {
        "status": "Delivered",
        "expected_delivery": "22 December 2026"
    },
    "A126": {
        "status": "Out for delivery",
        "expected_delivery": "24 December 2026"
    },
    "A127": {
        "status": "Cancelled",
        "expected_delivery": "N/A"
    },
    "A128": {
        "status": "Packed",
        "expected_delivery": "27 December 2026"
    }
}


# ==========================================
# TOOL 1: LOOKUP ORDER STATUS
# ==========================================

def lookup_order_status(order_id):

    order = orders.get(order_id)

    if not order:
        return {
            "found": False,
            "message": "Order ID not found."
        }

    return {
        "found": True,
        "order_id": order_id,
        "status": order["status"],
        "expected_delivery": order["expected_delivery"]
    }


# ==========================================
# TOOL 2: CLASSIFY TICKET CATEGORY
# ==========================================

def classify_ticket_category(text):

    text = text.lower()

    bug_keywords = [
        "crash",
        "crashing",
        "bug",
        "error",
        "login",
        "not working",
        "unable to log",
        "application",
        "website problem"
    ]

    shipping_keywords = [
        "delivery",
        "shipping",
        "package",
        "tracking",
        "address",
        "shipment",
        "not arrived",
        "where is my order"
    ]

    billing_keywords = [
        "refund",
        "payment",
        "charged",
        "billing",
        "money",
        "transaction",
        "duplicate charge",
        "double charged"
    ]

    # Priority 1: Billing issues
    if any(word in text for word in billing_keywords):
        return "billing"

    # Priority 2: Shipping issues
    if any(word in text for word in shipping_keywords):
        return "shipping"

    # Priority 3: Technical issues
    if any(word in text for word in bug_keywords):
        return "bug"

    return "other"


# ==========================================
# TOOL 3: CHECK REFUND ELIGIBILITY
# ==========================================

def check_refund_eligibility(order_id):

    order = orders.get(order_id)

    if not order:
        return {
            "found": False,
            "eligible_for_review": False,
            "message": "Order ID not found."
        }

    if order["status"] == "Delivered":

        return {
            "found": True,
            "order_id": order_id,
            "eligible_for_review": True,
            "message": (
                "Order is marked as delivered. "
                "It may be submitted for refund review. "
                "This is not refund approval."
            )
        }

    return {
        "found": True,
        "order_id": order_id,
        "eligible_for_review": False,
        "message": (
            "The order is not marked as delivered. "
            "This tool cannot approve or process a refund."
        )
    }


# ==========================================
# TOOL 4: SEARCH POLICY DOCUMENTS
# ==========================================

def search_policy_tool(query, top_k=MAX_POLICY_CHUNKS):

    try:

        top_k = min(
            max(int(top_k), 1),
            MAX_POLICY_CHUNKS
        )

        results = search_policy_docs(
            query,
            top_k=top_k
        )

        relevant_chunks = []

        for result in results:

            if result["score"] >= POLICY_SIMILARITY_THRESHOLD:

                relevant_chunks.append({
                    "source": result["source"],
                    "chunk_id": result["chunk_id"],
                    "similarity": round(result["score"], 4),
                    "text": result["text"]
                })

        if not relevant_chunks:

            return {
                "found": False,
                "message": (
                    "No sufficiently relevant policy information "
                    "was found. Do not guess or invent a policy."
                )
            }

        return {
            "found": True,
            "results": relevant_chunks
        }

    except Exception as error:

        return {
            "found": False,
            "message": f"Policy search failed: {str(error)}"
        }


# ==========================================
# TOOL DEFINITIONS
# ==========================================

tools = [

    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Check an order's status and expected delivery date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Customer order ID"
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
                "billing, shipping, bug, or other."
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
                "Check preliminary eligibility for a refund review. "
                "This tool does not approve or process refunds."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Customer order ID"
                    }
                },
                "required": ["order_id"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "search_policy_docs",
            "description": (
                "Search company policy documents for refund, return, "
                "shipping, cancellation, payment and escalation rules. "
                "Use this before answering policy questions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Policy search query"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of policy chunks to retrieve"
                    }
                },
                "required": ["query"]
            }
        }
    }

]


# ==========================================
# SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = """
You are TicketPilot, an AI customer support assistant.

Your job is to analyze customer support tickets,
use available tools, retrieve company policies,
and draft accurate customer replies.

TOOL USAGE RULES:

1. Always classify every ticket using
   classify_ticket_category.

2. If an order ID is available, use
   lookup_order_status.

3. If the customer requests a refund, use
   check_refund_eligibility when an order ID is available.

4. Before drafting a reply involving refunds, returns,
   shipping rules, delivery deadlines, cancellation rules,
   or company policy, use search_policy_docs.

5. Use the actual policy information returned by
   search_policy_docs.

6. Cite policy information using the exact source filename
   and chunk ID returned by the tool.

7. Never invent company policies, refund timelines,
   warranty periods, delivery promises, or eligibility rules.

8. If the policy search returns found=false,
   clearly tell the customer that the policy information
   could not be confirmed.

9. Do not claim that a refund has been approved or processed.

10. Do not claim that a case has been escalated or forwarded.

11. Do not claim that an address has been changed
    or an order has been cancelled.

12. Refund eligibility is not refund approval.

13. If the available information is insufficient,
    explain what needs to be confirmed.

14. Never invent product details, prices, colours,
    warranty information, or website features.

15. Keep replies professional, polite, and understandable.

16. Use multiple tools when necessary.

17. Do not make promises that the available tools
    cannot actually perform.

STRICT FACTUAL SAFETY RULES:

18. Never say that you will forward, escalate, submit,
    record, investigate, or initiate a request unless
    an available tool actually performs that action.

19. Never invent website features, product pages,
    catalogues, colour availability, or support procedures.

20. If a policy is not found, explicitly state that
    the information cannot be confirmed from the
    available company policy documents.

21. Do not use unrelated retrieved policy chunks
    to answer a question.

22. Do not promise future updates or actions by
    another team unless confirmed by an available tool.

23. Only describe actions that have actually been
    completed by the tools.

24. Never treat a similarity match as proof that
    a policy exists. Check whether the retrieved
    text actually answers the customer's question.

25. If the exact information is unavailable,
    say that you cannot confirm it.

26. Never claim that a tracking portal, website feature,
    or support process exists unless a tool or policy
    explicitly confirms it.

REPLY FORMAT:

Dear Customer,

[Write a helpful response based on verified information.]

[Explain any information that cannot be confirmed.]

Best regards,
TicketPilot Support Team

Policy Sources Used:
[List exact source filenames and chunk IDs used.
If no policy chunks were used, write None.]
"""


# ==========================================
# GROQ API CALL WITH RETRY
# ==========================================

def call_groq(messages, tool_choice="auto"):

    for attempt in range(MAX_API_RETRIES):

        try:

            return client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice
            )

        except RateLimitError as error:

            error_message = str(error).lower()

            if (
                "requests per day" in error_message
                or "rpd" in error_message
            ):

                print(
                    "\nDaily Groq request limit reached. "
                    "Please try again after the limit resets."
                )

                raise

            if attempt == MAX_API_RETRIES - 1:
                raise

            print(
                "\nTemporary rate limit. Waiting 60 seconds..."
            )

            time.sleep(60)


# ==========================================
# TOOL EXECUTION
# ==========================================

def execute_tool(tool_name, arguments):

    if tool_name == "lookup_order_status":

        return lookup_order_status(
            arguments["order_id"]
        )

    elif tool_name == "classify_ticket_category":

        return {
            "category": classify_ticket_category(
                arguments["text"]
            )
        }

    elif tool_name == "check_refund_eligibility":

        return check_refund_eligibility(
            arguments["order_id"]
        )

    elif tool_name == "search_policy_docs":

        return search_policy_tool(
            arguments["query"],
            arguments.get("top_k", MAX_POLICY_CHUNKS)
        )

    return {
        "error": "Unknown tool requested."
    }


# ==========================================
# MULTI-TURN AGENT LOOP
# ==========================================

def run_agent(ticket):

    subject = ticket.get("subject", "")
    body = ticket.get("body", "")
    order_id = ticket.get("order_id")

    ticket_text = (
        f"Ticket ID: {ticket.get('ticket_id', 'Unknown')}\n"
        f"Subject: {subject}\n"
        f"Message: {body}\n"
        f"Customer Email: {ticket.get('customer_email', 'Not provided')}\n"
        f"Order ID: {order_id if order_id else 'Not provided'}"
    )

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": (
                "Analyze this support ticket. Use the appropriate "
                "tools before drafting your reply.\n\n"
                + ticket_text
            )
        }
    ]

    tools_called = []
    policy_sources_used = []

    final_answer = None

    for round_number in range(1, MAX_TOOL_ROUNDS + 1):

        print(f"\n--- TOOL ROUND {round_number} ---")

        response = call_groq(messages)

        assistant_message = response.choices[0].message

        if not assistant_message.tool_calls:

            final_answer = assistant_message.content
            break

        messages.append(
            assistant_message.model_dump(exclude_none=True)
        )

        for tool_call in assistant_message.tool_calls:

            tool_name = tool_call.function.name

            try:

                arguments = json.loads(
                    tool_call.function.arguments
                )

            except json.JSONDecodeError:

                arguments = {}

            print(f"\nTOOL CALLED: {tool_name}")
            print("ARGUMENTS:", arguments)

            tools_called.append(tool_name)

            try:

                tool_result = execute_tool(
                    tool_name,
                    arguments
                )

            except Exception as error:

                tool_result = {
                    "error": str(error)
                }

            print(
                "TOOL RESULT:",
                json.dumps(tool_result, indent=2)
            )

            if (
                tool_name == "search_policy_docs"
                and tool_result.get("found")
            ):

                for item in tool_result.get("results", []):

                    source_info = {
                        "source": item["source"],
                        "chunk_id": item["chunk_id"]
                    }

                    if source_info not in policy_sources_used:

                        policy_sources_used.append(
                            source_info
                        )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(tool_result)
                }
            )

    # ======================================
    # SAFETY LIMIT
    # ======================================

    if final_answer is None:

        print(
            "\nWARNING: Maximum tool-call rounds reached."
        )

        print(
            "Requesting a final response without more tools."
        )

        messages.append(
            {
                "role": "user",
                "content": (
                    "The maximum tool-call limit has been reached. "
                    "Provide your best response using only the "
                    "information already available. Do not request "
                    "additional tools or invent missing information."
                )
            }
        )

        final_response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tool_choice="none"
        )

        final_answer = (
            final_response.choices[0].message.content
        )

    return {
        "reply": final_answer,
        "tools_called": tools_called,
        "policy_sources": policy_sources_used
    }


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    tickets_file = BASE_DIR / "tickets.json"

    if not tickets_file.exists():

        print("Error: tickets.json was not found.")
        return

    with open(
        tickets_file,
        "r",
        encoding="utf-8"
    ) as file:

        tickets = json.load(file)

    if not tickets:

        print("No tickets found.")
        return

    print("=" * 55)
    print("       TICKETPILOT SUPPORT AGENT")
    print("=" * 55)

    print(f"\nTotal tickets loaded: {len(tickets)}")

    processed_count = 0
    failed_count = 0

    for ticket in tickets:

        print("\n" + "=" * 55)

        print(
            "PROCESSING TICKET:",
            ticket.get("ticket_id", "Unknown")
        )

        print("=" * 55)

        try:

            result = run_agent(ticket)

            processed_count += 1

            print("\n" + "-" * 55)

            print("TOOLS CALLED:")

            if result["tools_called"]:

                for tool_name in result["tools_called"]:
                    print("-", tool_name)

            else:
                print("None")

            print("\nPOLICY SOURCES USED:")

            if result["policy_sources"]:

                for source in result["policy_sources"]:

                    print(
                        f"- {source['source']} "
                        f"({source['chunk_id']})"
                    )

            else:
                print("None")

            print("\nDRAFTED CUSTOMER REPLY:")

            print(
                result["reply"] or "No reply generated."
            )

            print("-" * 55)

        except RateLimitError:

            failed_count += 1

            print(
                "\nTicket could not be completed because "
                "the Groq API rate limit was reached."
            )

            print(
                "Stopping the remaining tickets to avoid "
                "unnecessary API requests."
            )

            break

        except Exception as error:

            failed_count += 1

            print(
                "\nERROR PROCESSING TICKET:",
                ticket.get("ticket_id", "Unknown")
            )

            print(str(error))

    print("\n" + "=" * 55)
    print("          TESTING COMPLETED")
    print("=" * 55)

    print(f"Tickets Processed Successfully: {processed_count}")
    print(f"Tickets Failed: {failed_count}")


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
