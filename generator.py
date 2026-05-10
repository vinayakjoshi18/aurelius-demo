"""Content generation service — drafts responses and articles."""

import os
from anthropic import Anthropic
from openai import OpenAI

anthropic_client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
openai_client    = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))

RESPONSE_SYSTEM = (
    "You are a helpful customer support agent. Write responses that are "
    "empathetic, professional, and actionable. Keep replies under 200 words."
)

ARTICLE_SYSTEM = (
    "You are a technical writer creating help-centre articles. "
    "Use clear headings, bullet points, and plain language."
)


def draft_support_response(ticket_summary: str, category: str) -> str:
    """
    Draft a professional reply to a support ticket.

    Uses Claude Sonnet for high-quality, empathetic writing.
    """
    response = anthropic_client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=400,
        system=RESPONSE_SYSTEM,
        messages=[
            {
                "role": "user",
                "content": (
                    f"Category: {category}\n\n"
                    f"Ticket summary:\n{ticket_summary}\n\n"
                    "Draft a professional reply."
                ),
            }
        ],
    )
    return response.content[0].text


def generate_faq_article(topic: str, common_issues: list[str]) -> str:
    """Generate a help-centre FAQ article for a given product topic."""
    issues_text = "\n".join(f"- {issue}" for issue in common_issues)
    prompt = (
        f"Write a help-centre article about: {topic}\n\n"
        f"Common issues to cover:\n{issues_text}\n\n"
        "Include: overview, step-by-step solutions, and a troubleshooting checklist."
    )

    response = openai_client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": ARTICLE_SYSTEM},
            {"role": "user",   "content": prompt},
        ],
        max_tokens=1024,
        temperature=0.4,
    )
    return response.choices[0].message.content


def rewrite_for_tone(text: str, tone: str = "friendly") -> str:
    """Rewrite a piece of text in the specified tone."""
    response = anthropic_client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=512,
        messages=[
            {
                "role": "user",
                "content": (
                    f"Rewrite the following text in a {tone} tone. "
                    f"Keep the same meaning.\n\n{text}"
                ),
            }
        ],
    )
    return response.content[0].text
