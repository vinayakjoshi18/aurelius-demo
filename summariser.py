"""Summarisation service for customer support tickets."""

import os
from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))

SUMMARISE_SYSTEM = (
    "You are a professional customer support specialist. "
    "Your job is to produce clear, concise summaries."
)

SUMMARISE_PROMPT = (
    "Read the following support ticket and produce a 3-sentence summary "
    "capturing: the customer's main issue, what they have already tried, "
    "and the urgency level. Be concise and factual.\n\nTicket:\n{ticket}"
)

EXTRACT_PROMPT = (
    "Extract the following fields from the ticket below as valid JSON only. "
    "Fields: customer_id (string), product (string), issue_category (string), "
    "priority (high | medium | low), sentiment (positive | neutral | negative)."
    "\n\nTicket:\n{ticket}"
)

BATCH_SIZE = 50


class TicketSummariser:
    """Summarises and extracts structured data from support tickets."""

    def __init__(self, calls_per_day: int = 1000) -> None:
        self.calls_per_day = calls_per_day
        self.total_processed = 0

    def summarise(self, ticket: str, urgent: bool = False) -> dict:
        """
        Summarise a single support ticket.

        Args:
            ticket: Raw ticket text from the support queue.
            urgent: When True, reduces max_tokens for faster turnaround.

        Returns:
            dict with keys 'summary' (str) and 'model_used' (str).
        """
        prompt   = SUMMARISE_PROMPT.format(ticket=ticket)
        max_tok  = 256 if urgent else 512

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": SUMMARISE_SYSTEM},
                {"role": "user",   "content": prompt},
            ],
            max_tokens=max_tok,
            temperature=0.3,
        )
        self.total_processed += 1
        return {
            "summary":    response.choices[0].message.content,
            "model_used": "gpt-4o",
        }

    def batch_summarise(self, tickets: list[str]) -> list[dict]:
        """Summarise a batch of tickets sequentially."""
        results = []
        for i in range(0, len(tickets), BATCH_SIZE):
            chunk = tickets[i : i + BATCH_SIZE]
            for ticket in chunk:
                results.append(self.summarise(ticket))
        return results

    def extract_fields(self, ticket: str) -> dict:
        """
        Extract structured fields from a ticket using GPT-4o.

        Returns parsed JSON with customer metadata.
        """
        import json

        prompt = EXTRACT_PROMPT.format(ticket=ticket)

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a data extraction assistant. "
                        "Always respond with valid JSON only, no prose."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=256,
            temperature=0.0,
        )
        raw = response.choices[0].message.content.strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"error": "parse_failed", "raw": raw}
