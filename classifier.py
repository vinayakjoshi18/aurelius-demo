"""Text classification service — routes tickets to the right support team."""

import os
from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))

CATEGORIES = [
    "billing",
    "technical_support",
    "account_management",
    "product_feedback",
    "general_inquiry",
]

CLASSIFY_PROMPT = (
    "Classify the following customer message into exactly one of these categories: "
    f"{', '.join(CATEGORIES)}. "
    "Reply with only the category name, nothing else.\n\nMessage:\n{{message}}"
)


def classify_ticket(message: str) -> str:
    """Route a support message to the correct team category."""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "system",
                "content": "You are a support ticket classifier. Always reply with a single category.",
            },
            {"role": "user", "content": CLASSIFY_PROMPT.format(message=message)},
        ],
        max_tokens=20,
        temperature=0.0,
    )
    result = response.choices[0].message.content.strip().lower()
    return result if result in CATEGORIES else "general_inquiry"


def classify_batch(messages: list[str]) -> list[str]:
    """Classify a list of messages, returning parallel list of categories."""
    return [classify_ticket(msg) for msg in messages]


def classify_with_confidence(message: str) -> dict:
    """Return category + a confidence proxy based on message clarity."""
    category = classify_ticket(message)
    word_count = len(message.split())
    confidence = min(0.95, 0.5 + word_count / 100)
    return {"category": category, "confidence": round(confidence, 2)}
