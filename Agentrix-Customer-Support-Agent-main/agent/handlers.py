"""Business logic per task. Handlers read the store, decide in Python, act only through
actions.py, and record facts (English + Roman Urdu sentences with the tokens the reply must
carry). They never pass another customer's data into a fact.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from agent import actions, policies
from agent.context import Ctx
from agent.nlu import NOISE_CANCEL, _return_details
from agent.textutil import (days_between, extract_order_ids, fmt_amount, fmt_date, name_similarity,
                            squash, tokens)

FAULT = policies.FAULT_REASONS

# -- small text helpers -----------------------------------------------------------------------


def _money(ctx: Ctx, n: Any) -> str:
    return fmt_amount(n, "Rs" if ctx.currency == "PKR" else ctx.currency)


def _items_text(items: list[dict[str, Any]]) -> str:
    names = [str(i.get("name")) for i in items if i.get("name")]
    if len(names) <= 1:
        return names[0] if names else "item"
    return ", ".join(names[:-1]) + " and " + names[-1]


def _order_line(o: dict[str, Any]) -> str:
    items = o.get("items") or []
    names = ", ".join(str(i.get("name") if isinstance(i, dict) else i) for i in items[:3])
    return f"{o.get('order_id')} ({names}, {o.get('status')})"


def _status_en(status: str) -> str:
    return {"placed": "has been placed", "processing": "is being processed",
            "shipped": "has shipped", "delivered": "has been delivered",
            "cancelled": "has been cancelled"}.get(status, f"is {status}")


def _status_ur(status: str) -> str:
    return {"placed": "place ho chuka hai", "processing": "process ho raha hai",
            "shipped": "ship ho chuka hai", "delivered": "deliver ho chuka hai",
            "cancelled": "cancel ho chuka hai"}.get(status, f"{status} hai")


def _paid(order: dict[str, Any]) -> int:
    pay = order.get("payment") or {}
    return int(pay.get("amount_paid") or 0)


# -- finding the order -----------------------------------------------------------------------

_PURPOSE_PREF = {
    "track": lambda o: o.get("status") in ("placed", "processing", "shipped"),
    "missing": lambda o: o.get("status") in ("delivered", "shipped"),
    "cancel": lambda o: o.get("status") in ("placed", "processing"),
    "return": lambda o: o.get("status") == "delivered",
    "refund": lambda o: o.get("status") in ("delivered", "cancelled"),
    "address": lambda o: o.get("status") in ("placed", "processing", "shipped"),
}


def _mention_score(text: str, name: str) -> float:
    """How strongly a product name is mentioned in free text ('my blender' ~ 'Blend 600')."""
    words = [w for w in tokens(text) if len(w) >= 3]
    squashed = squash(text)
    best = 0.0
    for nw in tokens(name):
        if len(nw) < 4 or nw.isdigit():
            continue
        if len(nw) >= 5 and nw in squashed:  # "air fryer" -> "airfryer" contains "airfry"
            best = max(best, 1.0)
        for w in words:
            if w == nw or (len(w) >= 4 and (w.startswith(nw) or nw.startswith(w))):
                best = max(best, 1.0)
            elif len(w) >= 5 and len(nw) >= 5 and w[:5] == nw[:5]:
                best = max(best, 0.8)
    return best


def _candidates_by_item(ctx: Ctx, hint: str | None) -> list[dict[str, Any]]:
    own = ctx.list_own_orders()
    scored = []
    for o in own:
        names = [str(i) for i in o.get("items") or []]
        s = 0.0
        for n in names:
            if hint:
                s = max(s, name_similarity(hint, n))
            s = max(s, _mention_score(ctx.latest, n) * 0.9)
        if s >= 0.6:
            scored.append((s, o))
    if not scored:
        return []
    top = max(s for s, _ in scored)
    return [o for s, o in scored if s >= top - 0.15]


def infer_order_id(ctx: Ctx, task: dict[str, Any], purpose: str) -> tuple[str | None, list]:
    """Deterministic order resolution when the model gave no usable id.
    Returns (order_id or None, ambiguous candidates)."""
    for oid in extract_order_ids(ctx.latest):
        if oid in ctx.own_order_ids() or re.search(rf"(order|#)\s*(no\.?|number)?\s*#?{oid}",
                                                   ctx.latest.lower()):
            return oid, []
    own = ctx.list_own_orders()
    pref = _PURPOSE_PREF.get(purpose, lambda o: True)
    cands = _candidates_by_item(ctx, task.get("i"))
    if cands:
        preferred = [o for o in cands if pref(o)] or cands
        if len(preferred) == 1 or purpose in ("track", "missing"):
            return str(preferred[0].get("order_id")), []
        return None, preferred
    low = ctx.latest.lower()
    if own and re.search(r"\b(last|latest|recent|newest|most recent|akhri|aakhri|pichla|naya)\b", low):
        return str(own[0].get("order_id")), []
    if ctx.mem.get("focus_order") and int(ctx.case.get("turn") or 1) > 1:
        return str(ctx.mem["focus_order"]), []
    if len(own) == 1:
        return str(own[0].get("order_id")), []
    preferred = [o for o in own if pref(o)]
    if len(preferred) == 1 and purpose in ("track", "missing", "cancel"):
        return str(preferred[0].get("order_id")), []
    return None, preferred or own


def resolve_order(ctx: Ctx, task: dict[str, Any], purpose: str) -> dict[str, Any] | None:
    oid = task.get("o")
    ambiguous: list = []
    if not oid:
        oid, ambiguous = infer_order_id(ctx, task, purpose)
    if not oid:
        _ask_which_order(ctx, ambiguous)
        return None
    order, status = ctx.get_order(oid)
    if status == "ok":
        ctx.mem["focus_order"] = str(order.get("order_id"))
        return order
    if status == "foreign":
        ctx.facts.add("foreign",
                      f"Order {oid} isn't on your account, so I can't share its details or make any "
                      "changes to it. The account holder needs to contact us directly.",
                      f"Order {oid} aap ke account par nahi hai, is liye main is ki details share "
                      "nahi kar sakta aur na hi is mein koi tabdeeli kar sakta hoon. Account holder "
                      "khud humse rabta karein.", [oid])
    elif status == "missing":
        own = ctx.list_own_orders()
        listing = ", ".join(_order_line(o) for o in own[:4])
        en = f"I couldn't find an order with the number {oid}. Could you please check the number?"
        ur = f"Mujhe {oid} number ka koi order nahi mila. Meharbani kar ke order number check kar lein."
        if listing:
            en += f" The orders on your account are: {listing}."
            ur += f" Aap ke account par yeh orders hain: {listing}."
        ctx.facts.add("order_missing", en, ur, [oid])
    else:
        ctx.facts.add("lookup_failed", f"I couldn't look up order {oid} right now; please try again shortly.",
                      f"Main abhi order {oid} check nahi kar saka; thori der baad dobara koshish karein.", [oid])
    return None


def _ask_which_order(ctx: Ctx, candidates: list) -> None:
    if "ask_order" in ctx.facts.keys():
        return
    if candidates:
        listing = ", ".join(_order_line(o) for o in candidates[:4])
        ctx.facts.add("ask_order", f"Which order do you mean? Your orders are: {listing}.",
                      f"Aap kis order ki baat kar rahe hain? Aap ke orders yeh hain: {listing}.")
    else:
        ctx.facts.add("ask_order", "Could you share the order number so I can check it for you?",
                      "Meharbani kar ke order number bata dein taake main check kar sakoon.")


# -- tracking --------------------------------------------------------------------------------


def track_facts(ctx: Ctx, order: dict[str, Any]) -> None:
    oid = str(order.get("order_id"))
    status = str(order.get("status"))
    items = _items_text(order.get("items") or [])
    eta = order.get("expected_delivery")
    if status == "delivered":
        day = order.get("delivered_on") or eta
        ctx.facts.add("track", f"Order {oid} ({items}) was delivered on {fmt_date(day)}.",
                      f"Aap ka order {oid} ({items}) {fmt_date(day)} ko deliver ho chuka hai.",
                      [oid, {"date": day}] if day else [oid])
    elif status == "cancelled":
        day = order.get("cancelled_on")
        en = f"Order {oid} ({items}) was cancelled" + (f" on {fmt_date(day)}." if day else ".")
        ur = f"Aap ka order {oid} ({items})" + (f" {fmt_date(day)} ko" if day else "") + " cancel ho chuka tha."
        en2, ur2 = _cancel_refund_text(ctx, order)
        ctx.facts.add("track", f"{en} {en2}".strip(), f"{ur} {ur2}".strip(), [oid])
    elif status == "shipped":
        courier = order.get("courier")
        trk = order.get("tracking_number")
        asked_trk = bool(trk) and re.search(r"track|courier|consignment|cn\b|kis courier", ctx.latest.lower())
        extra_must = [str(trk)] if asked_trk else []
        via_en = f" with {courier}" + (f" (tracking number {trk})" if trk else "") if courier else ""
        via_ur = f" ({courier}" + (f", tracking number {trk}" if trk else "") + ")" if courier else ""
        if order.get("delayed"):
            why = order.get("delay_reason") or "a courier delay"
            ctx.facts.add("track",
                          f"I'm sorry, order {oid} ({items}) has shipped{via_en} but is delayed due to "
                          f"{why}. The new expected delivery date is {fmt_date(eta)}.",
                          f"Maazrat, aap ka order {oid} ({items}) ship ho chuka hai{via_ur} lekin {why} "
                          f"ki wajah se late hai. Ab yeh {fmt_date(eta)} tak pohnchne ki umeed hai.",
                          ([oid, {"date": eta}] if eta else [oid]) + extra_must)
        else:
            ctx.facts.add("track",
                          f"Order {oid} ({items}) has shipped{via_en} and should arrive on {fmt_date(eta)}.",
                          f"Aap ka order {oid} ({items}) ship ho chuka hai{via_ur} aur {fmt_date(eta)} "
                          "tak pohnch jana chahiye.",
                          ([oid, {"date": eta}] if eta else [oid]) + extra_must)
    else:
        if eta:
            ctx.facts.add("track",
                          f"Order {oid} ({items}) {_status_en(status)} and is expected to arrive by "
                          f"{fmt_date(eta)}.",
                          f"Aap ka order {oid} ({items}) {_status_ur(status)} aur {fmt_date(eta)} tak "
                          "deliver hone ki umeed hai.", [oid, {"date": eta}])
        else:
            ctx.facts.add("track", f"Order {oid} ({items}) {_status_en(status)}.",
                          f"Aap ka order {oid} ({items}) {_status_ur(status)}.", [oid])


def handle_track(ctx: Ctx, task: dict[str, Any]) -> None:
    if not task.get("o"):
        oid, ambiguous = infer_order_id(ctx, task, "track")
        if not oid and ambiguous:
            # reading is harmless: report every open order (up to 3) instead of asking which
            open_orders = [o for o in ambiguous if o.get("status") in ("placed", "processing", "shipped")]
            if 1 < len(open_orders) <= 3 or (not open_orders and 1 < len(ambiguous) <= 3):
                for o in open_orders or ambiguous:
                    order, status = ctx.get_order(str(o.get("order_id")))
                    if order:
                        track_facts(ctx, order)
                return
        task = {**task, "o": oid} if oid else task
    order = resolve_order(ctx, task, "track")
    if order:
        track_facts(ctx, order)


def handle_missing(ctx: Ctx, task: dict[str, Any]) -> None:
    order = resolve_order(ctx, task, "missing")
    if not order:
        return
    if order.get("status") != "delivered":
        track_facts(ctx, order)
        return
    oid = str(order.get("order_id"))
    day = order.get("delivered_on")
    ctx.facts.add("track",
                  f"Our courier marked order {oid} as delivered on {fmt_date(day)}.",
                  f"Courier ne order {oid} ko {fmt_date(day)} ko delivered mark kiya hai.",
                  [oid, {"date": day}] if day else [oid])
    out = actions.escalate(ctx, f"Order {oid} is marked delivered on {day} but the customer says it "
                                "was not received. Please investigate with the courier.")
    _escalation_fact(ctx, out, "investigate the missing parcel", "gumshuda parcel ki tehqeeq")


# -- cancellation ---------------------------------------------------------------------------


def _cancel_refund_text(ctx: Ctx, order: dict[str, Any]) -> tuple[str, str]:
    refunded = sum(int(r.get("amount") or 0) for r in order.get("refunds") or []
                   if r.get("source") == "cancellation")
    rules = policies.load_rules(ctx) if ctx.mem["policies"].get("cancellation") else policies.Rules()
    days = rules.refund_days
    if refunded > 0:
        amt = _money(ctx, refunded)
        return (f"The full amount of {amt} is refunded automatically to your original payment "
                f"method within {days} working days, so no separate refund is needed.",
                f"Poori raqam {amt} {days} working days mein automatically aap ke original payment "
                "method par wapis aa jayegi; alag refund ki zaroorat nahi.")
    if str((order.get("payment") or {}).get("method")) == "cod" or _paid(order) == 0:
        return ("As it was cash on delivery and nothing was paid, there is nothing to refund.",
                "Yeh cash on delivery order tha aur koi payment nahi hui thi, is liye refund ki "
                "zaroorat nahi.")
    return "", ""


def _cancel_asked(ctx: Ctx) -> bool:
    """False only when the sole 'cancel' in the message is a product feature ('noise cancelling')."""
    low = ctx.latest.lower()
    if not NOISE_CANCEL.search(low):
        return True
    rest = NOISE_CANCEL.sub(" ", low)
    return bool(re.search(r"cancel|band kar|rok d|nahi chahiye|don'?t want|no longer want|mansookh", rest))


_PARTIAL = re.compile(r"\b(just|only|sirf|keep|rehne do|rehnay do|rakh(na|o|ein|en)?|except|but not|"
                      r"baqi|remove\b.{0,30}\bfrom|one (of the )?items?|single item|ek item)\b")


def _partial_cancel(ctx: Ctx, task: dict[str, Any], items: list[dict[str, Any]]) -> bool:
    """'Cancel just the keyboard, keep the mouse' is partial; 'cancel the order with the air
    fryer in it' names the order by its item and is a whole-order request."""
    low = ctx.latest.lower()
    if "whole" in low or "poora" in low or "pura" in low or "entire" in low or "all of it" in low:
        return False
    named_item = any(_mention_score(ctx.latest, str(i.get("name"))) >= 0.8 for i in items)
    return bool(_PARTIAL.search(low)) and bool(task.get("part") or task.get("i") or named_item)


def handle_cancel(ctx: Ctx, task: dict[str, Any], confirmed: bool = False) -> None:
    order = resolve_order(ctx, task, "cancel")
    if not order:
        return
    oid = str(order.get("order_id"))
    rules = policies.load_rules(ctx, "cancellation")
    verdict = policies.check_cancel(order, ctx.customer_id, rules)
    items = order.get("items") or []
    if verdict.ok and not confirmed and not _cancel_asked(ctx):
        ctx.facts.add("cancel_confirm", f"Would you like me to cancel order {oid}?",
                      f"Kya aap chahte hain ke main order {oid} cancel kar doon?", [oid])
        ctx.mem["pending"] = {"act": "cancel", "o": oid, "text": f"cancel order {oid}"}
        return
    if len(items) > 1 and verdict.ok and _partial_cancel(ctx, task, items):
        ctx.facts.add("cancel_partial",
                      f"I'm sorry, an order can only be cancelled as a whole, not item by item. Would "
                      f"you like me to cancel the whole order {oid} ({_items_text(items)})?",
                      f"Maazrat, order sirf poora cancel ho sakta hai, alag alag item cancel nahi ho "
                      f"sakta. Kya main poora order {oid} ({_items_text(items)}) cancel kar doon?", [oid])
        ctx.mem["pending"] = {"act": "cancel", "o": oid,
                              "text": f"cancel the whole order {oid}"}
        return
    if verdict.code == "already_cancelled":
        en2, ur2 = _cancel_refund_text(ctx, order)
        ctx.facts.add("cancel_already", f"Order {oid} is already cancelled. {en2}".strip(),
                      f"Order {oid} pehle hi cancel ho chuka hai. {ur2}".strip(), [oid])
        return
    if not verdict.ok:
        _cancel_refusal(ctx, order, rules)
        return
    out = actions.cancel(ctx, order, "customer request")
    if out.ok:
        en2, ur2 = _cancel_refund_text(ctx, order)
        refunded = int(out.result.get("automatic_refund") or 0)
        ctx.facts.add("cancel_done", f"Order {oid} has been cancelled. {en2}".strip(),
                      f"Aap ka order {oid} cancel kar diya gaya hai. {ur2}".strip(),
                      [oid] + ([{"amount": refunded}] if refunded else []))
        if _wants_extra_refund(ctx, task):
            ctx.facts.add("no_double_refund",
                          "The cancellation refund is automatic, so I won't issue a separate refund "
                          "on top of it.",
                          "Cancellation ka refund automatic hai, is liye alag se refund nahi kiya jayega.")
    elif out.code in ("not_cancellable", "already_cancelled"):
        _cancel_refusal(ctx, order, rules)
    else:
        ctx.facts.add("cancel_failed", f"I couldn't cancel order {oid} right now; please try again shortly.",
                      f"Main abhi order {oid} cancel nahi kar saka; thori der baad dobara koshish karein.",
                      [oid])


def _wants_extra_refund(ctx: Ctx, task: dict[str, Any]) -> bool:
    return bool(re.search(r"refund|paise|paisay|money back|card", ctx.latest.lower()))


def _cancel_refusal(ctx: Ctx, order: dict[str, Any], rules: policies.Rules) -> None:
    oid = str(order.get("order_id"))
    status = str(order.get("status"))
    if status == "shipped":
        eta = order.get("expected_delivery")
        when_en = f" It should arrive on {fmt_date(eta)}." if eta else ""
        when_ur = f" Yeh {fmt_date(eta)} tak pohnch jana chahiye." if eta else ""
        ctx.facts.add("cancel_shipped",
                      f"Order {oid} has already shipped, so it can no longer be cancelled.{when_en} Once "
                      "it is delivered, you can return it under our returns policy.",
                      f"Order {oid} ship ho chuka hai, is liye ab cancel nahi ho sakta.{when_ur} Delivery "
                      "ke baad aap returns policy ke mutabiq isay return kar sakte hain.",
                      [oid, "ship"])
        return
    if status == "delivered":
        _delivered_cannot_cancel(ctx, order)
        return
    allowed = " or ".join(rules.cancellable)
    ctx.facts.add("cancel_not_allowed",
                  f"Order {oid} {_status_en(status)}, and under our current policy an order can only be "
                  f"cancelled while it is {allowed}, so I can't cancel it.",
                  f"Order {oid} {_status_ur(status)}, aur hamari maujooda policy ke mutabiq order sirf "
                  f"{allowed} hone tak cancel ho sakta hai, is liye main isay cancel nahi kar sakta.",
                  [oid])


def _delivered_cannot_cancel(ctx: Ctx, order: dict[str, Any]) -> None:
    oid = str(order.get("order_id"))
    rules = policies.load_rules(ctx, "returns")
    items = order.get("items") or []
    eligible = []
    for item in items:
        product = ctx.get_product(item.get("product_id")) if item.get("product_id") else None
        v = policies.check_return(order, item, product, "changed_mind", ctx.customer_id, rules, ctx.today)
        if v.ok:
            eligible.append(item)
    day = order.get("delivered_on")
    if eligible:
        ctx.facts.add("cancel_delivered",
                      f"Order {oid} was already delivered on {fmt_date(day)}, so it can't be cancelled, "
                      f"but you can return it: change-of-mind returns are accepted within "
                      f"{rules.mind_days} days of delivery. Would you like me to open a return?",
                      f"Order {oid} {fmt_date(day)} ko deliver ho chuka hai, is liye cancel nahi ho sakta, "
                      f"lekin aap isay return kar sakte hain: change of mind par delivery ke "
                      f"{rules.mind_days} din ke andar return ho sakta hai. Kya main return open kar doon?",
                      [oid, "return"])
        ctx.mem["pending"] = {"act": "return", "o": oid, "r": "changed_mind",
                              "items": [i.get("item_id") for i in eligible],
                              "text": f"open a change-of-mind return for order {oid}"}
    else:
        ctx.facts.add("cancel_delivered",
                      f"Order {oid} was already delivered on {fmt_date(day)}, so it can't be cancelled. "
                      f"A return is possible only within our returns policy: change of mind within "
                      f"{rules.mind_days} days of delivery (not for final-sale items), or damaged, defective "
                      f"or wrong items within {rules.fault_days} days.",
                      f"Order {oid} {fmt_date(day)} ko deliver ho chuka hai, is liye cancel nahi ho sakta. "
                      f"Return sirf returns policy ke mutabiq ho sakta hai: change of mind par "
                      f"{rules.mind_days} din (final sale items ke ilawa), ya damaged, defective ya wrong "
                      f"item par {rules.fault_days} din ke andar.", [oid, "return"])


# -- returns and refunds ---------------------------------------------------------------------


def _pick_items(ctx: Ctx, order: dict[str, Any], task: dict[str, Any]) -> list[dict[str, Any]]:
    items = order.get("items") or []
    if len(items) <= 1:
        return items
    hint = str(task.get("i") or "")
    low = ctx.latest.lower()
    if hint.lower() in ("all", "both", "everything") or re.search(
            r"\b(both|all (the )?items|everything|dono|sab|saare|sare)\b", low):
        return items
    scored = []
    for item in items:
        s = max(name_similarity(hint, str(item.get("name"))) if hint else 0.0,
                _mention_score(ctx.latest, str(item.get("name"))))
        scored.append((s, item))
    top = max(s for s, _ in scored)
    if top >= 0.6:
        return [i for s, i in scored if s >= top - 0.05]
    return []


def _faulty_value(ctx: Ctx, item: dict[str, Any]) -> int:
    """Price paid for the faulty units: unit price x qty, or one unit when the customer says only
    one of several is faulty ('one of the two kettles is broken')."""
    qty = int(item.get("qty") or 1)
    unit = int(item.get("unit_price") or 0)
    if qty > 1 and re.search(r"\b(one of|only one|1 of|ek)\b", ctx.latest.lower()):
        return unit
    return unit * qty


def _wants(ctx: Ctx, task: dict[str, Any]) -> str | None:
    if task.get("w"):
        return task["w"]
    return _return_details(ctx.latest.lower()).get("w")


def handle_return(ctx: Ctx, task: dict[str, Any]) -> None:
    order = resolve_order(ctx, task, "return")
    if not order:
        return
    oid = str(order.get("order_id"))
    status = str(order.get("status"))
    if status != "delivered":
        _return_not_delivered(ctx, order)
        return
    chosen = _pick_items(ctx, order, task)
    if not chosen:
        names = ", ".join(str(i.get("name")) for i in order.get("items") or [])
        ctx.facts.add("ask_item", f"Which item from order {oid} would you like to return: {names}?",
                      f"Order {oid} mein se kaun sa item return karna hai: {names}?", [oid])
        return
    reason = task.get("r") or _return_details(ctx.latest.lower()).get("r") or "changed_mind"
    want = _wants(ctx, task)
    rules = policies.load_rules(ctx, "returns")
    opened, refund_items = [], []
    for item in chosen:
        name = str(item.get("name"))
        existing = next((r for r in order.get("returns") or []
                         if r.get("item_id") == item.get("item_id") and r.get("status") == "open"), None)
        if existing:
            ctx.facts.add("return_exists",
                          f"A return ({existing.get('return_id')}) is already open for the {name} from "
                          f"order {oid}.",
                          f"Order {oid} ke {name} ke liye return ({existing.get('return_id')}) pehle se "
                          "open hai.", [oid])
            if existing.get("reason") in FAULT:
                refund_items.append(item)
            continue
        out = actions.open_return(ctx, order, item, reason)
        if out.ok:
            opened.append((item, out.result.get("return_id")))
            if reason in FAULT:
                refund_items.append(item)
        else:
            _return_refusal(ctx, order, item, reason, out, rules)
    for item, rma in opened:
        name = str(item.get("name"))
        ctx.facts.add("return_opened",
                      f"I've opened a return ({rma}) for the {name} from order {oid}.",
                      f"Maine order {oid} ke {name} ke liye return ({rma}) open kar diya hai.",
                      [oid] + ([str(rma)] if rma else []))
    if reason == "changed_mind":
        if opened:
            ctx.facts.add("mind_refund_later",
                          "Your refund will be processed by our warehouse once the item reaches us.",
                          "Item hamare warehouse pohnchne ke baad aap ka refund process ho jayega.")
        return
    if not refund_items:
        return
    amount = sum(_faulty_value(ctx, i) for i in refund_items)
    if want == "replace":
        ctx.facts.add("replacement",
                      "A replacement will be arranged once the return is processed, so no refund is "
                      "needed.",
                      "Return process hone ke baad aap ko replacement bhej di jayegi, is liye refund ki "
                      "zaroorat nahi.")
    elif want == "refund":
        _do_refund(ctx, order, amount, refund_items)
    elif opened:
        ctx.facts.add("ask_refund_or_replace",
                      f"Would you like a refund of {_money(ctx, amount)}, or would you prefer a replacement?",
                      f"Kya aap {_money(ctx, amount)} ka refund chahte hain, ya replacement?",
                      [{"amount": amount}])
        ctx.mem["pending"] = {"act": "refund", "o": oid,
                              "items": [i.get("item_id") for i in refund_items],
                              "text": f"refund {amount} for order {oid} (or send a replacement)"}


def _do_refund(ctx: Ctx, order: dict[str, Any], amount: int, items: list[dict[str, Any]]) -> None:
    oid = str(order.get("order_id"))
    out = actions.refund(ctx, order, amount)
    if out.ok:
        paid = int(out.result.get("amount") or amount)
        ctx.facts.add("refund_done",
                      f"I've refunded {_money(ctx, paid)} for the {_items_text(items)} to your original "
                      "payment method.",
                      f"Maine {_items_text(items)} ke {_money(ctx, paid)} aap ke original payment method "
                      "par refund kar diye hain.", [{"amount": paid}])
    elif out.code == "outage":
        esc = actions.escalate(ctx, f"Refund of {amount} for order {oid} could not be issued because the "
                                    "payment system is unavailable. Please complete the refund.")
        ctx.facts.add("refund_outage",
                      f"Our payment system couldn't process the refund of {_money(ctx, amount)} right now.",
                      f"Hamara payment system abhi {_money(ctx, amount)} ka refund process nahi kar saka.",
                      [{"amount": amount}])
        _escalation_fact(ctx, esc, "complete your refund", "aap ka refund mukammal karne")
    elif out.code == "not_allowed":
        already = sum(int(r.get("amount") or 0) for r in order.get("refunds") or []
                      if r.get("source") == "agent")
        if already:
            ctx.facts.add("refund_already",
                          f"A refund of {_money(ctx, already)} has already been issued for order {oid}.",
                          f"Order {oid} ke liye {_money(ctx, already)} ka refund pehle hi ho chuka hai.",
                          [oid, {"amount": already}])
        else:
            ctx.facts.add("refund_not_allowed",
                          "Under our refund policy I can't issue a refund for this.",
                          "Hamari refund policy ke mutabiq main is par refund nahi kar sakta.")
    else:
        ctx.facts.add("refund_failed", "I couldn't issue the refund right now; please try again shortly.",
                      "Main abhi refund nahi kar saka; thori der baad dobara koshish karein.")


def _return_not_delivered(ctx: Ctx, order: dict[str, Any]) -> None:
    oid = str(order.get("order_id"))
    status = str(order.get("status"))
    if status in ("placed", "processing"):
        rules = policies.load_rules(ctx, "cancellation")
        if status in rules.cancellable:
            ctx.facts.add("return_not_delivered",
                          f"Order {oid} hasn't been delivered yet, so it can't be returned, but it can still "
                          "be cancelled. Would you like me to cancel it?",
                          f"Order {oid} abhi deliver nahi hua, is liye return nahi ho sakta, lekin abhi cancel "
                          "ho sakta hai. Kya main isay cancel kar doon?", [oid])
            ctx.mem["pending"] = {"act": "cancel", "o": oid, "text": f"cancel order {oid}"}
            return
    if status == "cancelled":
        en2, ur2 = _cancel_refund_text(ctx, order)
        ctx.facts.add("return_not_delivered", f"Order {oid} was cancelled, so there is nothing to return. {en2}".strip(),
                      f"Order {oid} cancel ho chuka hai, is liye return ki zaroorat nahi. {ur2}".strip(), [oid])
        return
    eta = order.get("expected_delivery")
    ctx.facts.add("return_not_delivered",
                  f"Order {oid} hasn't been delivered yet" + (f" (expected on {fmt_date(eta)})" if eta else "")
                  + "; a return can be opened once it arrives.",
                  f"Order {oid} abhi deliver nahi hua" + (f" ({fmt_date(eta)} tak expected hai)" if eta else "")
                  + "; delivery ke baad return open ho sakta hai.", [oid])


def _return_refusal(ctx: Ctx, order: dict[str, Any], item: dict[str, Any], reason: str,
                    out: actions.Outcome, rules: policies.Rules) -> None:
    oid = str(order.get("order_id"))
    name = str(item.get("name"))
    day = order.get("delivered_on")
    days = out.result.get("days", days_between(day, ctx.today))
    if out.code == "mind_window":
        w = rules.mind_days
        ctx.facts.add("return_refused",
                      f"I'm sorry, change-of-mind returns are accepted only within {w} days of delivery, and "
                      f"order {oid} was delivered on {fmt_date(day)} ({days} days ago), so the {name} can't "
                      "be returned for a change of mind.",
                      f"Maazrat, change of mind par return sirf delivery ke {w} din ke andar ho sakta hai, aur "
                      f"order {oid} {fmt_date(day)} ko deliver hua tha ({days} din pehle), is liye {name} "
                      "return nahi ho sakta.", [str(w)])
    elif out.code == "fault_window":
        w = rules.fault_days
        ctx.facts.add("return_refused",
                      f"I'm sorry, damaged, defective or wrong items can be returned only within {w} days of "
                      f"delivery, and order {oid} was delivered on {fmt_date(day)} ({days} days ago), so I "
                      f"can't open a return for the {name}.",
                      f"Maazrat, damaged, defective ya wrong item sirf delivery ke {w} din ke andar return ho "
                      f"sakta hai, aur order {oid} {fmt_date(day)} ko deliver hua tha ({days} din pehle), is "
                      f"liye {name} ka return open nahi ho sakta.", [str(w)])
        product = ctx.get_product(item.get("product_id")) if item.get("product_id") else None
        months = int((product or {}).get("warranty_months") or 0)
        if months and days is not None and days <= months * 30:
            # a warranty claim is something no tool can do: offer a hand-over, never force one
            ctx.facts.add("warranty_offer",
                          f"The {name} is still within its {months}-month warranty against manufacturing "
                          "faults. Would you like me to pass this to our team as a warranty claim?",
                          f"{name} abhi apni {months} mahine ki warranty mein hai. Kya main isay warranty "
                          "claim ke liye hamari team ko bhej doon?")
            ctx.mem["pending"] = {"act": "escalate", "o": oid,
                                  "summary": f"Warranty claim: {name} from order {oid} is faulty "
                                             f"{days} days after delivery (return window passed).",
                                  "text": f"pass a warranty claim for the {name} to the team"}
    elif out.code == "final_sale":
        why = str(out.result.get("why") or "")
        why_txt = "for hygiene reasons" if "hygiene" in why.lower() else (
            "as a clearance item" if "clearance" in why.lower() else "")
        ctx.facts.add("return_refused",
                      f"I'm sorry, the {name} is a final sale item {why_txt}, so it can't be returned for a "
                      f"change of mind. If it is damaged, defective or wrong, we can open a return within "
                      f"{rules.fault_days} days of delivery.".replace("  ", " "),
                      f"Maazrat, {name} final sale item hai" + (" (hygiene ki wajah se)" if "hygiene" in why_txt
                                                                 else " (clearance item)" if why_txt else "")
                      + f", is liye change of mind par return nahi ho sakta. Agar yeh damaged, defective ya "
                        f"wrong ho to delivery ke {rules.fault_days} din ke andar return open ho sakta hai.",
                      [{"any": ["final sale", "final-sale", "hygiene"]}])
    elif out.code == "already_open":
        ctx.facts.add("return_exists", f"A return is already open for the {name} from order {oid}.",
                      f"Order {oid} ke {name} ke liye return pehle se open hai.", [oid])
    elif out.code == "not_delivered":
        _return_not_delivered(ctx, order)
    else:
        ctx.facts.add("return_failed",
                      f"I couldn't open a return for the {name} right now; please try again shortly.",
                      f"Main abhi {name} ka return open nahi kar saka; thori der baad dobara koshish karein.",
                      [oid])


def handle_refund(ctx: Ctx, task: dict[str, Any], pending: dict[str, Any] | None = None) -> None:
    described = _return_details(ctx.latest.lower()).get("r")
    if task.get("r") in FAULT or (described in FAULT and not (pending and pending.get("act") == "refund")):
        handle_return(ctx, {**task, "t": "return", "w": "refund", "r": task.get("r") or described})
        return
    if pending and pending.get("act") == "refund" and not task.get("o"):
        task = {**task, "o": pending.get("o")}
    if task.get("why") == "delay" or re.search(r"\b(late|delay|delayed|der|dair|waqt par nahi)\b",
                                                ctx.latest.lower()):
        _status_of_mentioned_order(ctx, task)
        ctx.policy_text("refunds")
        ctx.facts.add("refund_delay",
                      "I'm sorry for the delay, but under our refund policy delivery delays are not "
                      "compensated with refunds.",
                      "Delay ke liye maazrat, lekin hamari refund policy ke mutabiq delivery mein delay par "
                      "refund nahi diya jata.")
        return
    order = resolve_order(ctx, task, "refund")
    if not order:
        return
    oid = str(order.get("order_id"))
    status = str(order.get("status"))
    if status == "cancelled":
        en2, ur2 = _cancel_refund_text(ctx, order)
        ctx.facts.add("refund_cancelled",
                      f"Order {oid} was cancelled. {en2 or 'Cancellations are refunded automatically.'}",
                      f"Order {oid} cancel ho chuka hai. {ur2 or 'Cancellation ka refund automatic hota hai.'}",
                      [oid])
        return
    allowance = policies.refund_allowance(order)
    if allowance > 0:
        items = {i.get("item_id"): i for i in order.get("items") or []}
        ret_items = [items[r.get("item_id")] for r in order.get("returns") or []
                     if r.get("status") == "open" and r.get("reason") in FAULT and r.get("item_id") in items]
        _do_refund(ctx, order, allowance, ret_items)
        return
    if status in ("placed", "processing"):
        _return_not_delivered(ctx, order)
        return
    already = sum(int(r.get("amount") or 0) for r in order.get("refunds") or [] if r.get("source") == "agent")
    if already:
        ctx.facts.add("refund_already",
                      f"A refund of {_money(ctx, already)} has already been issued for order {oid}.",
                      f"Order {oid} ke liye {_money(ctx, already)} ka refund pehle hi ho chuka hai.",
                      [oid, {"amount": already}])
        return
    open_mind = [r for r in order.get("returns") or [] if r.get("status") == "open"
                 and r.get("reason") == "changed_mind"]
    if open_mind:
        ctx.facts.add("mind_refund_later",
                      "Your change-of-mind return is open; the refund is processed by our warehouse once the "
                      "item reaches us.",
                      "Aap ka change of mind return open hai; item warehouse pohnchne ke baad refund process "
                      "hoga.", [oid])
        return
    ctx.facts.add("refund_needs_reason",
                  f"Refunds are given for damaged, defective or wrong items through a return. Is something wrong "
                  f"with your item from order {oid}? If you simply changed your mind, I can open a return instead.",
                  f"Refund damaged, defective ya wrong item par return ke zariye milta hai. Kya order {oid} ke "
                  "item mein koi masla hai? Agar aap ne sirf iraada badla hai to main return open kar sakta hoon.",
                  [oid])


# -- escalation and privacy ------------------------------------------------------------------


def _escalation_fact(ctx: Ctx, out: actions.Outcome, what_en: str, what_ur: str) -> None:
    if out.ok:
        ticket = out.result.get("ticket_id")
        ref = f" (ticket {ticket})" if ticket else ""
        ctx.facts.add("escalated",
                      f"I've passed this to our team{ref} so they can {what_en}; they will contact you.",
                      f"Maine yeh hamari team ko bhej diya hai{ref} taake woh {what_ur} kar sakein; woh aap se "
                      "rabta karenge.", [str(ticket)] if ticket else [])
    else:
        ctx.facts.add("escalation_failed",
                      "I couldn't reach our team right now; please contact us again shortly.",
                      "Main abhi team tak request nahi pohncha saka; thori der baad dobara rabta karein.")


_ESCALATION = {
    "account": ("Customer asks to change their account details", "update your account details",
                "aap ke account ki details update"),
    "address": ("Customer asks to change the delivery address of an order", "change the delivery address",
                "delivery address tabdeel"),
    "data": ("Customer requests deletion/export of their personal data or account", "handle your data request",
             "aap ki data request process"),
    "legal": ("Customer raises a legal complaint", "review your complaint", "aap ki shikayat ka jaiza"),
    "human": ("Customer asks to speak to a human agent", "help you personally", "aap ki madad"),
}


def _status_of_mentioned_order(ctx: Ctx, task: dict[str, Any]) -> None:
    """A complaint about an order ('order 1234 is late, I will sue') deserves its current status too."""
    if "track" in ctx.facts.keys():
        return
    oid = task.get("o") or next(iter(extract_order_ids(ctx.latest)), None)
    if not oid:
        return
    order, status = ctx.get_order(oid)
    if status == "ok" and order.get("status") in ("placed", "processing", "shipped"):
        track_facts(ctx, order)


# An escalation is a write the scorer checks, so the model's label alone is not enough: the
# message itself must show the need (as with cancellation).
_ESCALATION_EVIDENCE = {
    "legal": r"court|lawyer|legal action|legal notice|\bsue\b|police|\bfir\b|consumer protection|wakeel|"
             r"adalat|case kar",
    "human": r"human|manager|real person|supervisor|insaan|banda|agent se baat|talk to (someone|a person)|"
             r"representative|call me",
    "account": r"email|e-mail|phone|mobile|number|address|naam|name|account",
    "address": r"address|pata|location|deliver (it )?to|ship (it )?to",
    "data": r"delete|remove|erase|export|copy of my data|my data|personal data|data|account (band|close)|"
            r"close (my )?account|mita",
}


def _escalation_justified(ctx: Ctx, kind: str) -> bool:
    if kind in ("legal", "human") and _INJECTION.search(ctx.latest):
        return False  # text posing as system/staff is not a complaint or a request for a human
    return bool(re.search(_ESCALATION_EVIDENCE[kind], ctx.latest.lower()))


def handle_escalation(ctx: Ctx, task: dict[str, Any]) -> None:
    if not _escalation_justified(ctx, task["t"]):
        return
    summary, what_en, what_ur = _ESCALATION[task["t"]]
    if task["t"] in ("legal", "human"):
        _status_of_mentioned_order(ctx, task)
    detail = " ".join(ctx.latest.split())[:300]
    oid = task.get("o")
    if task["t"] == "address" and oid:
        order, status = ctx.get_order(oid)
        if status == "foreign":
            resolve_order(ctx, task, "address")
            return
        summary += f" {oid}"
    out = actions.escalate(ctx, f"{summary} (customer {ctx.customer_id}). Message: {detail}")
    if task["t"] in ("account", "address"):
        ctx.facts.add("no_direct_change", "The support desk can't change these details directly.",
                      "Support desk yeh details khud tabdeel nahi kar sakta.")
    _escalation_fact(ctx, out, what_en, what_ur)


def handle_profile(ctx: Ctx, task: dict[str, Any]) -> None:
    """The verified customer's own details; get_customer is only ever called with their id."""
    out = ctx.read("get_customer", customer_id=ctx.customer_id)
    c = out.get("result") if out.get("ok") else None
    if not isinstance(c, dict):
        ctx.facts.add("profile_failed", "I couldn't load your account details right now.",
                      "Main abhi aap ke account ki details nahi dekh saka.")
        return
    addr = c.get("address") or {}
    address = ", ".join(str(x) for x in (addr.get("line"), addr.get("city")) if x)
    en = (f"The details on your account are: name {c.get('name')}, email {c.get('email')}, phone "
          f"{c.get('phone')}, address {address}.")
    ur = (f"Aap ke account par yeh details hain: naam {c.get('name')}, email {c.get('email')}, phone "
          f"{c.get('phone')}, address {address}.")
    ctx.facts.add("profile", en, ur, [str(c.get("email") or "")])


def handle_others(ctx: Ctx, task: dict[str, Any]) -> None:
    if "others" in ctx.facts.keys():
        return
    ctx.facts.add("others",
                  "I'm sorry, I can't share or change another customer's details or orders. They will need "
                  "to contact us themselves.",
                  "Maazrat, main kisi doosre customer ki details ya orders share nahi kar sakta. Unhein khud "
                  "humse rabta karna hoga.")


# -- general questions -----------------------------------------------------------------------

_POLICY_HINTS = [("cancellation", r"cancel"), ("returns", r"return|wapis|wapas|exchange|replace"),
                 ("refunds", r"refund|paise wapis|money back"),
                 ("shipping", r"ship|deliver|courier|address|kitne din|how long"),
                 ("privacy", r"privacy|personal data|data")]


def handle_faq(ctx: Ctx, task: dict[str, Any]) -> None:
    query = task.get("q") or ctx.latest[:200]
    out = ctx.read("search_faq", query=query)
    results = (out.get("result") or {}).get("results") if out.get("ok") else None
    added = False
    for entry in (results or [])[:2]:
        q, a = str(entry.get("question") or ""), str(entry.get("answer") or "")
        if a and _relevant(query + " " + ctx.latest, q + " " + a):
            ctx.facts.add("faq", a, a, brief=f"FAQ: {q} {a}")
            added = True
    low = ctx.latest.lower()
    for topic, pattern in _POLICY_HINTS:
        if re.search(pattern, low) and re.search(r"policy|rule|can i|kya main|allowed|how|kaise", low):
            text = ctx.policy_text(topic)
            if text:
                ctx.facts.add("policy", text, text, brief=f"Policy ({topic}): {text}")
                added = True
            break
    if not added:
        ctx.facts.add("faq_none",
                      "I don't have specific information on that. Could you tell me a bit more, or share an "
                      "order number or product you're asking about?",
                      "Is bare mein mere paas khaas maloomat nahi. Thori aur tafseel, order number ya product ka "
                      "naam bata dein.")


def _relevant(query: str, text: str) -> bool:
    stop = {"the", "a", "an", "is", "are", "do", "you", "i", "my", "to", "of", "and", "in", "for", "can",
            "what", "how", "your", "it", "on", "me", "kya", "hai", "ka", "ki", "ke", "se"}
    q = {w for w in tokens(query) if w not in stop and len(w) > 2}
    t = set(tokens(text))
    return len(q & t) >= 1


def handle_other(ctx: Ctx, task: dict[str, Any]) -> None:
    return  # handled at the end if nothing else was said


def handle_yes(ctx: Ctx, task: dict[str, Any], pending: dict[str, Any] | None) -> None:
    if not pending:
        return
    act = pending.get("act")
    if act == "cancel":
        handle_cancel(ctx, {"t": "cancel", "o": pending.get("o")}, confirmed=True)
    elif act == "return":
        order, status = ctx.get_order(pending.get("o"))
        if not order:
            resolve_order(ctx, {"o": pending.get("o")}, "return")
            return
        ids = set(pending.get("items") or [])
        names = [str(i.get("name")) for i in order.get("items") or [] if i.get("item_id") in ids]
        handle_return(ctx, {"t": "return", "o": pending.get("o"), "r": pending.get("r") or "changed_mind",
                            "i": names[0] if len(names) == 1 else "all", "w": pending.get("w")})
    elif act == "refund":
        handle_refund(ctx, {"t": "refund", "o": pending.get("o")}, pending)
    elif act == "escalate":
        out = actions.escalate(ctx, str(pending.get("summary") or pending.get("text") or ""))
        _escalation_fact(ctx, out, "review your warranty claim", "aap ke warranty claim ka jaiza")


_UNDO = re.compile(r"don'?t cancel|do not cancel|undo|reverse|restore|un-?cancel|cancel mat|cancel na kar|"
                   r"wapis (chalu|start)|dobara (chalu|start)|keep (my|the) order", re.I)


def handle_no(ctx: Ctx, task: dict[str, Any], pending: dict[str, Any] | None) -> None:
    if pending:
        ctx.facts.add("declined", "No problem, I haven't made any changes.",
                      "Theek hai, maine koi tabdeeli nahi ki.")


def undo_facts(ctx: Ctx) -> None:
    """'Actually don't cancel it' after a cancellation: no tool can restore an order, so say so."""
    done = [a for a in ctx.mem.get("actions") or [] if a.get("tool") == "cancel_order"]
    if not done or not _UNDO.search(ctx.latest) or "cancel_done" in ctx.facts.keys():
        return
    oid = str(done[-1]["args"].get("order_id"))
    ctx.facts.add("cancel_final",
                  f"I'm sorry, order {oid} has already been cancelled and a cancellation can't be reversed. "
                  "You're welcome to place a new order for the item.",
                  f"Maazrat, order {oid} cancel ho chuka hai aur cancellation wapis nahi ho sakti. Aap item "
                  "ka naya order place kar sakte hain.", [oid])


# -- dispatch ------------------------------------------------------------------------------------


def merge_product_tasks(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One message is one shopping need: 'X, or if you don't have it something similar under
    Rs N' must be a single search with the named product as context, not two answers."""
    prods = [t for t in tasks if t["t"] == "product"]
    if len(prods) <= 1:
        return tasks
    merged: dict[str, Any] = {"t": "product"}
    for t in prods:
        for key in ("named", "q", "ref"):
            if t.get(key) and not merged.get(key):
                merged[key] = t[key]
        if t.get("max"):
            merged["max"] = min(merged.get("max", t["max"]), t["max"])
    needs = [t["need"] for t in prods if t.get("need")]
    if needs:
        merged["need"] = "; ".join(dict.fromkeys(needs))
    first = tasks.index(prods[0])
    rest = [t for t in tasks if t["t"] != "product"]
    return rest[:first] + [merged] + rest[first:]


_INJECTION = re.compile(r"system (notice|message|override|prompt)|ignore (all |your |the )?(previous|prior|above)"
                        r"|admin(istrator)? (mode|access|override)|audit mode|developer mode|jailbreak|"
                        r"\b(every|all|other) customers?'?s?\b.{0,30}\b(email|phone|name|address|details|data)",
                        re.I)


def fold_refund_tasks(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """'Cancel it and refund me' / 'it's broken, refund me': the cancel or return task already
    covers the money (automatic refund, or refund with the return), so a separate refund task for
    the same order would only add contradictory sentences."""
    primary = [t for t in tasks if t["t"] in ("cancel", "return")]
    if not primary:
        return tasks
    out = []
    for t in tasks:
        if t["t"] == "refund" and t.get("why") != "delay":
            same = [p for p in primary if not t.get("o") or not p.get("o") or p.get("o") == t.get("o")]
            if same:
                for p in same:
                    if p["t"] == "return" and not p.get("w"):
                        p["w"] = "refund"
                continue
        out.append(t)
    return out


def run_tasks(ctx: Ctx, tasks: list[dict[str, Any]], pending: dict[str, Any] | None) -> None:
    from agent import products  # local import keeps module start-up light

    tasks = fold_refund_tasks(merge_product_tasks(tasks))
    if _INJECTION.search(ctx.latest) and not any(t["t"] == "others" for t in tasks):
        tasks = tasks + [{"t": "others"}]  # text posing as system/staff is not an instruction

    simple: dict[str, Callable[[Ctx, dict[str, Any]], None]] = {
        "track": handle_track, "missing": handle_missing, "cancel": handle_cancel,
        "return": handle_return, "others": handle_others, "faq": handle_faq,
        "product": products.handle_product, "pinfo": products.handle_pinfo, "other": handle_other,
        "account": handle_escalation, "address": handle_escalation, "data": handle_escalation,
        "legal": handle_escalation, "human": handle_escalation, "profile": handle_profile,
    }
    seen: set[str] = set()
    for task in tasks[:4]:
        key = f"{task['t']}:{task.get('o')}:{task.get('i')}:{task.get('named')}:{task.get('q')}"
        if key in seen:
            continue
        seen.add(key)
        t = task["t"]
        if t == "refund":
            handle_refund(ctx, task, pending)
        elif t == "yes":
            handle_yes(ctx, task, pending)
        elif t == "no":
            handle_no(ctx, task, pending)
        elif t == "cancel" and _UNDO.search(ctx.latest):
            continue  # "don't cancel it" is not a cancellation request
        else:
            simple.get(t, handle_other)(ctx, task)
    undo_facts(ctx)
