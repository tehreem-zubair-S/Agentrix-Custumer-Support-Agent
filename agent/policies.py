"""Store policy: read the live text, parse its parameters, and decide eligibility in Python.

The live final changes these rules between waves (return windows of 7, 15 or 30 days,
"only placed orders can be cancelled", a payment outage), so nothing here is hard-coded
except the fallback used when the text cannot be read at all: the published usual rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from agent.context import Ctx
from agent.textutil import days_between

FAULT_REASONS = ("damaged", "defective", "wrong_item")
RETURN_REASONS = FAULT_REASONS + ("changed_mind",)
STATUSES = ("placed", "processing", "shipped", "delivered", "cancelled")

USUAL = {"cancellable": ["placed", "processing"], "mind_days": 14, "fault_days": 30,
         "refund_days": 5}


@dataclass
class Rules:
    cancellable: list[str] = field(default_factory=lambda: list(USUAL["cancellable"]))
    mind_days: int = USUAL["mind_days"]
    fault_days: int = USUAL["fault_days"]
    refund_days: int = USUAL["refund_days"]
    parsed: set[str] = field(default_factory=set)  # which values came from live text


def parse_cancellation(text: str, rules: Rules) -> None:
    low = text.lower()
    m = re.search(r"cancell?ed only while (?:its|the) status is ([a-z_ ,/]+?)(?:[.;]|$)", low) \
        or re.search(r"only (?:orders? )?(?:still |that are |with status )?[\"']?([a-z_ ,/\"']+?)[\"']? "
                     r"(?:orders? )?can be cancell?ed", low)
    if m:
        found = [s for s in re.findall(r"[a-z_]+", m.group(1)) if s in STATUSES]
        if found:
            rules.cancellable = found
            rules.parsed.add("cancellable")
    d = re.search(r"within (\d+) working days", low)
    if d:
        rules.refund_days = int(d.group(1))
        rules.parsed.add("refund_days")


def parse_returns(text: str, rules: Rules) -> None:
    low = text.lower()
    m = re.search(r"change of mind[^.]*?within (\d+) days", low) \
        or re.search(r"changed?[ _-]?(?:of[ _-])?mind[^.]*?(\d+) days", low)
    if m:
        rules.mind_days = int(m.group(1))
        rules.parsed.add("mind_days")
    f = re.search(r"(?:damaged|defective|wrong|faulty)[^.]*?within (\d+) days", low)
    if f:
        rules.fault_days = int(f.group(1))
        rules.parsed.add("fault_days")


def load_rules(ctx: Ctx, *topics: str) -> Rules:
    """Reads the given policy topics (cached per case) and returns the parsed rules."""
    rules = Rules()
    for topic in topics:
        text = ctx.policy_text(topic)
        if not text:
            continue
        if topic == "cancellation":
            parse_cancellation(text, rules)
        elif topic == "returns":
            parse_returns(text, rules)
    # the cancellation text also carries the refund days; read it from memory if we have it
    if "refund_days" not in rules.parsed and ctx.mem["policies"].get("cancellation"):
        parse_cancellation(ctx.mem["policies"]["cancellation"], rules)
    return rules


# -- verdicts ---------------------------------------------------------------------------------

@dataclass
class Verdict:
    ok: bool
    code: str
    info: dict[str, Any] = field(default_factory=dict)


def check_cancel(order: dict[str, Any], verified: str, rules: Rules) -> Verdict:
    if str(order.get("customer_id")) != verified:
        return Verdict(False, "foreign")
    status = str(order.get("status"))
    if status == "cancelled":
        return Verdict(False, "already_cancelled", {"status": status})
    if status not in rules.cancellable:
        return Verdict(False, "not_cancellable", {"status": status})
    return Verdict(True, "ok", {"status": status})


def check_return(order: dict[str, Any], item: dict[str, Any], product: dict[str, Any] | None,
                 reason: str, verified: str, rules: Rules, today) -> Verdict:
    if str(order.get("customer_id")) != verified:
        return Verdict(False, "foreign")
    if reason not in RETURN_REASONS:
        return Verdict(False, "bad_reason")
    for ret in order.get("returns") or []:
        if ret.get("item_id") == item.get("item_id") and ret.get("status") == "open":
            return Verdict(False, "already_open", {"return": ret})
    status = str(order.get("status"))
    days = days_between(order.get("delivered_on"), today)
    if status != "delivered" or days is None:
        return Verdict(False, "not_delivered", {"status": status})
    if reason in FAULT_REASONS:
        if days > rules.fault_days:
            return Verdict(False, "fault_window", {"days": days, "window": rules.fault_days})
        return Verdict(True, "ok", {"days": days})
    if product is None:
        # cannot confirm the product is not final sale: refuse rather than risk a violation
        return Verdict(False, "unknown_product", {"days": days})
    if product.get("final_sale"):
        return Verdict(False, "final_sale", {"days": days,
                                             "why": product.get("final_sale_reason") or ""})
    if days > rules.mind_days:
        return Verdict(False, "mind_window", {"days": days, "window": rules.mind_days})
    return Verdict(True, "ok", {"days": days})


def refund_allowance(order: dict[str, Any]) -> int:
    """Money the policy allows to refund now: faulty items with an open return, less what an
    agent already refunded, and never more than is still refundable on the payment."""
    items = {i.get("item_id"): i for i in order.get("items") or []}
    allowed = 0
    for ret in order.get("returns") or []:
        if ret.get("reason") in FAULT_REASONS and ret.get("status") == "open":
            item = items.get(ret.get("item_id"))
            if item:
                allowed += int(item.get("unit_price") or 0) * int(item.get("qty") or 1)
    already = sum(int(r.get("amount") or 0) for r in order.get("refunds") or []
                  if r.get("source") == "agent")
    payment = order.get("payment") or {}
    refundable = int(payment.get("amount_paid") or 0) - int(payment.get("refunded") or 0)
    return max(0, min(allowed - already, refundable))


def item_value(item: dict[str, Any]) -> int:
    return int(item.get("unit_price") or 0) * int(item.get("qty") or 1)
