"""Per-case state, budgets and the single doorway to the store's tools.

run() is called once per customer message, but the limits (15 tool calls, 10 model calls)
are per case. Memory that must survive between the turns of one case lives in _MEMORY,
keyed by case id and cleared when a new case starts (turn 1). Nothing is written to disk:
the server's file system is read-only.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from agent.textutil import norm_lang

TOOL_LIMIT = 15        # the game's hard limit per case
READ_STOP = 12         # reads stop here so writes always have room
MODEL_LIMIT = 10       # model.py refuses the 11th call
SOFT_DEADLINE = 30.0   # seconds; after this no new model call starts (limit is 60, and one
                       # slow call can take a while); templates still carry every fact

_MEMORY: dict[str, dict[str, Any]] = {}

WRITE_TOOLS = ("cancel_order", "create_return", "issue_refund", "escalate")


def case_memory(case: dict[str, Any]) -> dict[str, Any]:
    case_id = str(case.get("case_id", "?"))
    turn = int(case.get("turn") or 1)
    if turn <= 1 or case_id not in _MEMORY:
        _MEMORY.clear()  # one case at a time; keeps memory small
        _MEMORY[case_id] = {
            "tool_calls": 0,
            "policies": {},        # topic -> text (constant within a case)
            "products": {},        # product_id -> full details seen in this case
            "shown": [],           # product ids recommended so far, best first
            "pending": None,       # what the agent offered and awaits a yes for
            "focus_order": None,   # last order discussed
            "escalated": False,
            "actions": [],         # successful writes, for the record
            "ticket": None,
        }
    return _MEMORY[case_id]


@dataclass
class Facts:
    """What the reply must say. Each fact has an English and a Roman Urdu sentence and the
    tokens the reply must contain (order ids, dates, amounts, policy keywords)."""

    items: list[dict[str, Any]] = field(default_factory=list)

    def add(self, key: str, en: str, ur: str, must: list[Any] | None = None,
            brief: str | None = None) -> None:
        self.items.append({"key": key, "en": en, "ur": ur, "must": list(must or []),
                           "brief": brief or en})

    def keys(self) -> set[str]:
        return {f["key"] for f in self.items}

    def __bool__(self) -> bool:
        return bool(self.items)


class Ctx:
    """Everything one run() call needs: the case, the tools behind budgets, the model, memory."""

    def __init__(self, case: dict[str, Any], tools: Any, model: Any):
        self.case = case
        self.tools = tools
        self.model = model
        self.started = time.monotonic()
        self.mem = case_memory(case)
        self.customer_id = str(case.get("customer_id") or "")
        try:
            self.today = date.fromisoformat(str(case.get("today"))[:10])
        except (TypeError, ValueError):
            self.today = date.today()
        self.currency = case.get("currency") or "PKR"
        self.case_lang = norm_lang(case.get("language"), "en")
        self.lang = self.case_lang
        self.messages = [m for m in case.get("messages") or [] if isinstance(m, dict)]
        self.latest = next((str(m.get("text") or "") for m in reversed(self.messages)
                            if m.get("role") == "customer"), "")
        self.facts = Facts()
        self.products_out: list[str] = []   # recommendations (verified picks)
        self.info_products: list[str] = []  # products only looked up for a question
        self._cache: dict[str, dict[str, Any]] = {}
        self.foreign_orders: dict[str, dict[str, Any]] = {}  # fetched but not ours: never shown
        self.own_orders: list[dict[str, Any]] | None = None
        self.model_calls_here = 0

    # -- time and budgets -----------------------------------------------------------------

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def late(self) -> bool:
        return self.elapsed() > SOFT_DEADLINE

    @property
    def tool_calls(self) -> int:
        return int(self.mem.get("tool_calls", 0))

    def model_calls_left(self) -> int:
        used = None
        usage = getattr(self.model, "case", None)
        if usage is not None:
            used = getattr(usage, "calls", None)
        if not isinstance(used, int):
            used = self.mem.get("model_calls", 0)
        return max(0, MODEL_LIMIT - used)

    # -- tools ------------------------------------------------------------------------------

    def _call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.mem["tool_calls"] = self.tool_calls + 1
        try:
            out = self.tools.call(name, args)
        except Exception as exc:  # tools.call should never raise; be safe anyway
            out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if not isinstance(out, dict) or "ok" not in out:
            out = {"ok": False, "error": "unexpected tool response"}
        return out

    def read(self, name: str, fresh: bool = False, **args: Any) -> dict[str, Any]:
        """A read tool, cached for this turn. Returns {"ok", "result"|"error"}."""
        args = {k: v for k, v in args.items() if v is not None}
        key = f"{name}:{json.dumps(args, sort_keys=True)}"
        if not fresh and key in self._cache:
            return self._cache[key]
        if self.tool_calls >= READ_STOP:
            return {"ok": False, "error": "budget", "budget": True}
        out = self._call(name, args)
        if out.get("ok") or "no " in str(out.get("error", "")):
            self._cache[key] = out
        return out

    def write(self, name: str, **args: Any) -> dict[str, Any]:
        """A write tool. Only actions.py calls this, after its own checks."""
        assert name in WRITE_TOOLS
        if self.tool_calls >= TOOL_LIMIT:
            return {"ok": False, "error": "budget", "budget": True}
        out = self._call(name, args)
        if out.get("ok"):
            self.mem["actions"].append({"tool": name, "args": args, "result": out.get("result")})
        return out

    def forget(self, name: str, **args: Any) -> None:
        args = {k: v for k, v in args.items() if v is not None}
        self._cache.pop(f"{name}:{json.dumps(args, sort_keys=True)}", None)

    # -- convenient reads -------------------------------------------------------------------

    def list_own_orders(self) -> list[dict[str, Any]]:
        if self.own_orders is None:
            out = self.read("list_orders", customer_id=self.customer_id)
            orders = (out.get("result") or {}).get("orders") if out.get("ok") else None
            self.own_orders = [o for o in orders or [] if isinstance(o, dict)]
        return self.own_orders

    def own_order_ids(self) -> list[str]:
        return [str(o.get("order_id")) for o in self.list_own_orders()]

    def get_order(self, order_id: str, fresh: bool = False) -> tuple[dict[str, Any] | None, str]:
        """Returns (order, status) where status is ok | missing | foreign | error.
        A foreign order is kept aside and never returned to callers."""
        oid = str(order_id).strip().lstrip("#")
        out = self.read("get_order", fresh=fresh, order_id=oid)
        if not out.get("ok"):
            err = str(out.get("error", ""))
            if out.get("budget"):
                return None, "error"
            return None, "missing" if "no order" in err else "error"
        order = out.get("result") or {}
        if str(order.get("customer_id")) != self.customer_id:
            self.foreign_orders[oid] = order
            return None, "foreign"
        return order, "ok"

    def get_product(self, product_id: str) -> dict[str, Any] | None:
        pid = str(product_id).strip()
        if pid in self.mem["products"] and "specs" in self.mem["products"][pid]:
            return self.mem["products"][pid]
        out = self.read("get_product", product_id=pid)
        if not out.get("ok"):
            return None
        product = out.get("result") or {}
        self.mem["products"][pid] = product
        return product

    def policy_text(self, topic: str) -> str | None:
        cached = self.mem["policies"].get(topic)
        if cached:
            return cached
        out = self.read("get_policy", topic=topic)
        if not out.get("ok"):
            return None
        text = str((out.get("result") or {}).get("text") or "")
        if text:
            self.mem["policies"][topic] = text
        return text or None
