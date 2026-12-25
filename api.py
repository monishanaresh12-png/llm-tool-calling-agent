
import logging
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from main import run_agent, classify_ticket_category


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).parent

logging.basicConfig(
    filename=BASE_DIR / "triage.log",
    level=logging.INFO,
    format="%(asctime)s | %(message)s"
)

logger = logging.getLogger("TicketPilot")

app = FastAPI(
    title="TicketPilot API",
    description="AI-powered customer support ticket triage",
    version="1.0"
)


# ==========================================
# REQUEST MODEL
# ==========================================

class TicketRequest(BaseModel):

    ticket_id: str = "API-001"

    subject: str = Field(min_length=1)

    body: str = Field(min_length=1)

    order_id: str | None = None

    customer_email: str | None = None


# ==========================================
# HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "TicketPilot API is running!",
        "status": "online"
    }


# ==========================================
# TRIAGE ENDPOINT
# ==========================================

@app.post("/triage")
def triage_ticket(ticket: TicketRequest):

    subject = ticket.subject.strip()
    body = ticket.body.strip()

    # Validate empty input

    if not subject or not body:

        raise HTTPException(
            status_code=422,
            detail="Ticket subject and body cannot be empty."
        )

    ticket_data = ticket.model_dump()

    ticket_data["subject"] = subject
    ticket_data["body"] = body

    try:

        # Run the existing AI agent

        result = run_agent(ticket_data)

        # Classify the ticket

        category = classify_ticket_category(
            subject + " " + body
        )

        # Identify policy-related tickets

        policy_keywords = [
            "refund",
            "return",
            "shipping",
            "delivery",
            "cancellation",
            "cancel",
            "policy",
            "deadline"
        ]

        ticket_text = (
            subject + " " + body
        ).lower()

        policy_related = any(
            keyword in ticket_text
            for keyword in policy_keywords
        )

        # Check whether required tools were used

        policy_tool_used = (
            "search_policy_docs" in result["tools_called"]
        )

        # Conservative confidence check:
        # The current classifier does not calculate
        # numerical confidence scores.

        classification_confident = (
            category != "other"
        )

        # ======================================
        # HUMAN ESCALATION GUARDRAIL
        # ======================================

        if (
            not classification_confident
            or (
                policy_related
                and not policy_tool_used
            )
        ):

            outcome = "escalate_to_human"

            reply = (
                "This ticket requires human review because "
                "the available automated checks are insufficient. "
                "No unsupported policy information has been confirmed."
            )

        else:

            outcome = "completed"
            reply = result["reply"]

        # ======================================
        # API RESPONSE
        # ======================================

        response = {

            "ticket_id": ticket.ticket_id,

            "category": category,

            "reply": reply,

            "tools_used": result["tools_called"],

            "policy_sources": result["policy_sources"],

            "outcome": outcome

        }

        # ======================================
        # REQUEST LOGGING
        # ======================================

        logger.info(
            "ticket_id=%s | category=%s | tools=%s | "
            "outcome=%s | timestamp=%s",
            ticket.ticket_id,
            category,
            result["tools_called"],
            outcome,
            datetime.now(timezone.utc).isoformat()
        )

        return response

    except HTTPException:
        raise

    except Exception:

        logger.exception(
            "Triage failed for ticket %s",
            ticket.ticket_id
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "Ticket triage could not be completed. "
                "Please try again later or contact human support."
            )
        )
