
import json
from types import SimpleNamespace
from unittest.mock import patch

import main


class FakeToolCall:
    def __init__(self, round_number):
        self.id = f"call_{round_number}"
        self.function = SimpleNamespace(
            name="classify_ticket_category",
            arguments=json.dumps({
                "text": "The application has a technical error."
            })
        )


class FakeAssistantMessage:
    def __init__(self, round_number):
        self.tool_calls = [FakeToolCall(round_number)]
        self.content = None

    def model_dump(self, exclude_none=True):
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": self.tool_calls[0].id,
                    "type": "function",
                    "function": {
                        "name": self.tool_calls[0].function.name,
                        "arguments": self.tool_calls[0].function.arguments
                    }
                }
            ]
        }


def fake_response(round_number):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=FakeAssistantMessage(round_number)
            )
        ]
    )


def run_safety_test():

    print("=" * 50)
    print("TESTING 5-ROUND TOOL SAFETY LIMIT")
    print("=" * 50)

    ticket = {
        "ticket_id": "TEST001",
        "subject": "Application error",
        "body": "My application keeps showing an error.",
        "customer_email": "test@example.com",
        "order_id": None
    }

    fake_responses = [
        fake_response(i)
        for i in range(1, main.MAX_TOOL_ROUNDS + 1)
    ]

    final_mock = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Final response generated safely."
                )
            )
        ]
    )

    with patch(
        "main.call_groq",
        side_effect=fake_responses
    ) as mocked_groq:

        with patch(
            "main.client.chat.completions.create",
            return_value=final_mock
        ) as mocked_final:

            result = main.run_agent(ticket)

    print("\nTool rounds executed:", mocked_groq.call_count)
    print("Maximum allowed rounds:", main.MAX_TOOL_ROUNDS)

    print("\nFinal response:")
    print(result["reply"])

    print("\nFinal API call tool_choice:",
          mocked_final.call_args.kwargs["tool_choice"])

    if (
        mocked_groq.call_count == 5
        and mocked_final.call_count == 1
        and mocked_final.call_args.kwargs["tool_choice"] == "none"
    ):
        print("\nSUCCESS: Five-round safety limit verified!")
    else:
        print("\nFAILED: Safety limit test did not pass.")


if __name__ == "__main__":
    run_safety_test()
