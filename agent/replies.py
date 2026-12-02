"""Turns verified facts into the customer's reply.

The model rewrites the facts naturally in the customer's language. A validator then checks
that every required token survived (order ids, dates, amounts, policy keywords) and appends
the template sentence of any fact that lost one. Without a model, the templates are joined.
A final guard drops any reply that mentions a detail of another customer's order.
"""

from __future__ import annotations

import re

from agent import llm
from agent.context import Ctx
from agent.textutil import MONTHS, fact_present, has_urdu_script, tokens

MAX_CHARS = 1900

SYSTEM = """You write the reply of an online store's customer support agent. Use ONLY the FACTS you are given; they are already verified and final.
Rules:
- Write in the requested language. Roman Urdu means Urdu written in English letters; never use Urdu script.
- Keep every order number, date, amount, product name, day count and policy reason from the FACTS exactly.
- Do not add actions, promises, dates, prices or details that are not in the FACTS. Never claim something was done unless a FACT says so.
- If a FACT asks the customer a question, keep the question.
- Never mention internal codes other than order, return and ticket numbers. Never discuss other customers.
- 1 to 4 short, warm, professional sentences. No markdown, no lists, no sign-off."""

_GENERIC = {
    "en": "Hello! I can help with your orders, cancellations, returns, refunds and product questions. "
          "What can I do for you?",
    "ur": "Assalam o alaikum! Main aap ke orders, cancellation, returns, refunds aur products ke bare mein "
          "madad kar sakta hoon. Bataiye, main kya kar sakta hoon?",
}
_THANKS = {"en": "You're welcome! Is there anything else I can help you with?",
           "ur": "Aap ka shukriya! Kya main kisi aur cheez mein madad kar sakta hoon?"}


def _template(ctx: Ctx) -> str:
    lang = ctx.lang if ctx.lang in ("en", "ur") else "en"
    return " ".join(f[lang] for f in ctx.facts.items)


def _missing(ctx: Ctx, text: str) -> list[dict]:
    return [f for f in ctx.facts.items if any(not fact_present(m, text) for m in f["must"])]


def _foreign_leak(ctx: Ctx, text: str) -> bool:
    """True when the reply mentions any detail of an order that is not the customer's."""
    low = text.lower()
    words = set(tokens(low))
    for order in ctx.foreign_orders.values():
        for key in ("expected_delivery", "delivered_on", "shipped_on", "placed_on", "original_expected_delivery"):
            if order.get(key) and fact_present({"date": order[key]}, text):
                return True
        addr = (order.get("shipping_address") or {})
        line = str(addr.get("line") or "").lower()
        if line and line[:12] in low:
            return True
        for item in order.get("items") or []:
            for w in tokens(str(item.get("name"))):
                if len(w) >= 4 and not w.isdigit() and (w in words or w[:5] in low):
                    return True
        for key in ("tracking_number", "courier"):
            if order.get(key) and str(order[key]).lower() in low:
                return True
    return False


def _clean(text: str) -> str:
    text = re.sub(r"\*\*|__|`|^#+\s*", "", text, flags=re.M)
    text = re.sub(r"^(reply|agent|answer)\s*:\s*", "", text.strip(), flags=re.I)
    text = text.strip().strip('"').strip()
    if text and text[-1] not in ".!?)" and len(text) > 40:
        cut = max(text.rfind(". "), text.rfind("? "), text.rfind("! "))
        if cut > 20:
            text = text[: cut + 1]
    return " ".join(text.split())


def compose(ctx: Ctx) -> str:
    lang = ctx.lang if ctx.lang in ("en", "ur") else "en"
    if not ctx.facts:
        if re.search(r"\b(thank|thanks|shukriya|shukria|jazakallah|great|perfect)\b", ctx.latest.lower()):
            return _THANKS[lang]
        return _GENERIC[lang]
    template = _template(ctx)
    text = None
    if not ctx.late():
        facts = "\n".join(f"- {f[lang]}" for f in ctx.facts.items)
        user = (f"Customer's latest message: {' '.join(ctx.latest.split())[:600]}\n"
                f"Reply language: {'Roman Urdu' if lang == 'ur' else 'English'}\n"
                f"FACTS:\n{facts}")
        text = llm.ask(ctx, SYSTEM, user, max_tokens=150)
    if text:
        text = _clean(text)
    if not text or has_urdu_script(text) or "FACTS" in text or len(text) < 8:
        text = template
    else:
        for fact in _missing(ctx, text):
            text = f"{text} {fact[lang]}"
    if ctx.foreign_orders and text != template and _foreign_leak(ctx, text):
        text = template  # facts are built only from the customer's own data
    return text[:MAX_CHARS].strip() or _GENERIC[lang]


def safe_fallback(lang: str) -> str:
    return ("I'm sorry, something went wrong on my side. Could you please repeat your request?"
            if lang != "ur" else
            "Maazrat, mere system mein masla aa gaya. Meharbani kar ke apni baat dobara likh dein.")


__all__ = ["compose", "safe_fallback", "MONTHS"]
