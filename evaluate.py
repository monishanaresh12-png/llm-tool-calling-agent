
import json
from pathlib import Path

from main import classify_ticket_category, search_policy_tool


BASE_DIR = Path(__file__).parent

with open(BASE_DIR / "eval_tickets.json", "r", encoding="utf-8") as file:
    tickets = json.load(file)


def evaluate_ticket(ticket):

    text = ticket["subject"] + " " + ticket["body"]

    # Test category classification
    predicted_category = classify_ticket_category(text)

    category_pass = (
        predicted_category == ticket["expected_category"]
    )

    # Test policy retrieval when required
    expected_topic = ticket.get("expected_policy_topic")

    if expected_topic is None:
        policy_pass = True
        policy_result = "Not required"

    else:
        result = search_policy_tool(
            expected_topic + " policy"
        )

        if result.get("found"):
            retrieved_text = " ".join(
                item["source"] + " " + item["text"]
                for item in result["results"]
            ).lower()

            policy_pass = expected_topic in retrieved_text
        else:
            policy_pass = False

        policy_result = "PASS" if policy_pass else "FAIL"

    overall_pass = category_pass and policy_pass

    return {
        "ticket_id": ticket["ticket_id"],
        "expected_category": ticket["expected_category"],
        "predicted_category": predicted_category,
        "category_pass": category_pass,
        "policy_result": policy_result,
        "overall_pass": overall_pass
    }


def main():

    results = [evaluate_ticket(ticket) for ticket in tickets]

    print("\n========== TICKETPILOT EVALUATION ==========\n")

    for result in results:

        print(
            f"{result['ticket_id']} | "
            f"Category: {'PASS' if result['category_pass'] else 'FAIL'} | "
            f"Policy: {result['policy_result']} | "
            f"Overall: {'PASS' if result['overall_pass'] else 'FAIL'}"
        )

        if not result["category_pass"]:
            print(
                "  Expected:",
                result["expected_category"],
                "| Predicted:",
                result["predicted_category"]
            )

    total = len(results)
    passed = sum(result["overall_pass"] for result in results)

    category_correct = sum(
        result["category_pass"] for result in results
    )

    accuracy = (category_correct / total) * 100
    overall_accuracy = (passed / total) * 100

    print("\n============== SUMMARY ==============")
    print(f"Total tickets: {total}")
    print(f"Category correct: {category_correct}/{total}")
    print(f"Category accuracy: {accuracy:.2f}%")
    print(f"Overall passed: {passed}/{total}")
    print(f"Overall pass rate: {overall_accuracy:.2f}%")
    print("======================================")


if __name__ == "__main__":
    main()
