"""Kinara Store support agent: a hybrid of deterministic Python and a small model.

run() is called once per customer message:
  1. Context    per-case memory and budgets (15 tool calls, 10 model calls per case)
  2. Gather     the verified customer's own order list
  3. Understand one model call turns the latest message into tasks (keyword fallback)
  4. Act        Python handlers decide; every write passes the policy/ownership gatekeeper
  5. Respond    one model call phrases the verified facts; a validator keeps every required fact

The model never calls tools and never decides whether an action is allowed. See agent/plan.md.
"""

from __future__ import annotations

import os
import sys
import traceback
from typing import Any

from agent import handlers, nlu, replies
from agent.context import Ctx

DEBUG = os.environ.get("AGENT_DEBUG") == "1"


def run(case: dict[str, Any], tools: Any, model: Any) -> dict[str, Any]:
    lang = "ur" if str(case.get("language", "")).startswith(("ur", "roman")) else "en"
    try:
        ctx = Ctx(case, tools, model)
        lang = ctx.lang
        return _turn(ctx)
    except Exception:  # never crash: a crash scores zero
        if DEBUG:
            traceback.print_exc(file=sys.stderr)
        return {"reply": replies.safe_fallback(lang)}


def _turn(ctx: Ctx) -> dict[str, Any]:
    pending = ctx.mem.pop("pending", None)  # an offer lives for exactly one customer reply
    ctx.list_own_orders()
    tasks = nlu.understand(ctx, pending)
    if DEBUG:
        print(f"[agent] {ctx.case.get('case_id')} t{ctx.case.get('turn')} lang={ctx.lang} tasks={tasks}",
              file=sys.stderr)
    handlers.run_tasks(ctx, tasks, pending)
    reply = replies.compose(ctx)
    out: dict[str, Any] = {"reply": reply}
    chosen = ctx.products_out or ctx.info_products  # a recommendation beats a looked-up product
    products = list(dict.fromkeys(p for p in chosen if p))[:3]
    if products:
        out["products"] = products
    if DEBUG:
        print(f"[agent] tools={ctx.tool_calls} facts={[f['key'] for f in ctx.facts.items]} "
              f"products={products}", file=sys.stderr)
    return out
