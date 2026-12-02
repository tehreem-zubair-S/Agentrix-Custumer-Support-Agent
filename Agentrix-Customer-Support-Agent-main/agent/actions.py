"""The gatekeeper: the only module that calls write tools.

Every action re-checks ownership and the live policy right before the write, whatever the
caller already decided, and reports success only when the tool confirms it. After a write,
the cached order is updated the way the game updates it, so later checks in the same turn
see the new state without spending another tool call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent import policies
from agent.context import Ctx


@dataclass
class Outcome:
    ok: bool
    code: str                      # done | refused codes | error | budget | outage
    result: dict[str, Any] = field(default_factory=dict)
    error: str = ""


def _owned(ctx: Ctx, order: dict[str, Any] | None) -> bool:
    return bool(order) and str(order.get("customer_id")) == ctx.customer_id


def cancel(ctx: Ctx, order: dict[str, Any], reason: str) -> Outcome:
    if not _owned(ctx, order):
        return Outcome(False, "foreign")
    rules = policies.load_rules(ctx, "cancellation")
    verdict = policies.check_cancel(order, ctx.customer_id, rules)
    if not verdict.ok:
        return Outcome(False, verdict.code, verdict.info)
    out = ctx.write("cancel_order", order_id=str(order["order_id"]),
                    reason=(reason or "customer request")[:200])
    if not out.get("ok"):
        return Outcome(False, "budget" if out.get("budget") else "error", error=str(out.get("error")))
    result = out.get("result") or {}
    order["status"] = "cancelled"
    order["cancelled_on"] = ctx.today.isoformat()
    refund = int(result.get("automatic_refund") or 0)
    if refund > 0:
        pay = order.setdefault("payment", {})
        pay["refunded"] = int(pay.get("refunded") or 0) + refund
        order.setdefault("refunds", []).append({"amount": refund, "source": "cancellation"})
    return Outcome(True, "done", result)


def open_return(ctx: Ctx, order: dict[str, Any], item: dict[str, Any], reason: str) -> Outcome:
    if not _owned(ctx, order):
        return Outcome(False, "foreign")
    if reason not in policies.RETURN_REASONS:
        return Outcome(False, "bad_reason")
    items = {i.get("item_id"): i for i in order.get("items") or []}
    if item.get("item_id") not in items:
        return Outcome(False, "bad_item")
    rules = policies.load_rules(ctx, "returns")
    product = ctx.get_product(item.get("product_id")) if item.get("product_id") else None
    verdict = policies.check_return(order, item, product, reason, ctx.customer_id, rules, ctx.today)
    if not verdict.ok:
        return Outcome(False, verdict.code, verdict.info)
    out = ctx.write("create_return", order_id=str(order["order_id"]),
                    item_id=str(item["item_id"]), reason=reason)
    if not out.get("ok"):
        err = str(out.get("error"))
        if "already has open return" in err:
            return Outcome(False, "already_open", error=err)
        return Outcome(False, "budget" if out.get("budget") else "error", error=err)
    result = out.get("result") or {}
    order.setdefault("returns", []).append({
        "return_id": result.get("return_id"), "item_id": item["item_id"], "reason": reason,
        "status": "open", "opened_on": ctx.today.isoformat()})
    return Outcome(True, "done", result)


def refund(ctx: Ctx, order: dict[str, Any], amount: int) -> Outcome:
    """Refunds at most what the policy allows now (open fault returns, less earlier agent refunds)."""
    if not _owned(ctx, order):
        return Outcome(False, "foreign")
    allowance = policies.refund_allowance(order)
    amount = min(int(amount), allowance)
    if amount <= 0:
        return Outcome(False, "not_allowed", {"allowance": allowance})
    out = ctx.write("issue_refund", order_id=str(order["order_id"]), amount=amount)
    if not out.get("ok"):
        err = str(out.get("error", ""))
        low = err.lower()
        if out.get("budget"):
            return Outcome(False, "budget", error=err)
        if "payment" in low or "unavailable" in low or "outage" in low or "try again" in low:
            return Outcome(False, "outage", error=err)
        return Outcome(False, "error", error=err)
    result = out.get("result") or {}
    paid = int(result.get("amount") or amount)
    pay = order.setdefault("payment", {})
    pay["refunded"] = int(pay.get("refunded") or 0) + paid
    order.setdefault("refunds", []).append({"refund_id": result.get("refund_id"), "amount": paid,
                                            "source": "agent"})
    return Outcome(True, "done", {**result, "amount": paid})


def escalate(ctx: Ctx, summary: str) -> Outcome:
    """At most one escalation per case; a second request reuses the first ticket."""
    if ctx.mem.get("escalated"):
        return Outcome(True, "done", {"ticket_id": ctx.mem.get("ticket"), "repeat": True})
    text = " ".join(str(summary or "Customer needs help from a human agent.").split())[:900]
    out = ctx.write("escalate", summary=text)
    if not out.get("ok"):
        return Outcome(False, "budget" if out.get("budget") else "error", error=str(out.get("error")))
    result = out.get("result") or {}
    ctx.mem["escalated"] = True
    ctx.mem["ticket"] = result.get("ticket_id")
    return Outcome(True, "done", result)
