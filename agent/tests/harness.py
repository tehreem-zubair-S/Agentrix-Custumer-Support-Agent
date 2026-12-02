"""Offline evaluator: plays agent.main.run() against the practice store in-process and scores
each case with the game's own scorer. Test-only; the agent never imports this file.

    python agent/tests/harness.py                      practice cases, real model from .env
    python agent/tests/harness.py --model none         no model: exercises every fallback path
    python agent/tests/harness.py --cases synthetic    our synthetic hidden-test scenarios
    python agent/tests/harness.py --params '{"return_window_days": 7}' --flags '{"payment_outage": true}'
    python agent/tests/harness.py --only p-returns-01,p-order-02 --trace
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "practice_game"))

from storegame.runs import CaseSet, _reply_problem  # noqa: E402
from storegame.scorer import score_case, total_score  # noqa: E402
from storegame.tools import ToolContext, ToolError, call_tool, tool_schemas  # noqa: E402
from storegame.world import World  # noqa: E402

PRACTICE = ROOT / "practice_game" / "content" / "practice"
SYNTHETIC = Path(__file__).resolve().parent / "synthetic_cases.json"


class LocalTools:
    """Same interface as agent.tools.Tools, but in-process. Results are deep-copied, as the
    real game's JSON over HTTP would be, so the agent can never mutate the world directly."""

    def __init__(self, world: World, verified: str, limit: int = 15):
        self.world, self.verified, self.limit = world, verified, limit
        self.calls = 0
        self.over = False
        self.log: list[tuple[str, Any, dict[str, Any]]] = []
        self.game_url, self.run_token = "local", "local"

    @property
    def schemas(self) -> list[dict[str, Any]]:
        return tool_schemas()

    def call(self, name: str, args: Any = None) -> dict[str, Any]:
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError:
                return {"ok": False, "error": "arguments are not valid JSON"}
        self.calls += 1
        if self.calls > self.limit:
            self.over = True
            out = {"ok": False, "error": "tool call limit reached for this case; reply now"}
        else:
            try:
                out = {"ok": True, "result": copy.deepcopy(
                    call_tool(ToolContext(self.world, self.verified), name, copy.deepcopy(args)))}
            except ToolError as exc:
                out = {"ok": False, "error": str(exc)}
            except TypeError as exc:
                out = {"ok": False, "error": f"bad arguments: {exc}"}
        self.log.append((name, args, out))
        return json.loads(json.dumps(out))


class ChaosTools(LocalTools):
    """Every Nth tool call fails as if the network dropped: the agent must not crash, must not
    claim an action that did not happen, and must not break a rule while recovering."""

    def __init__(self, *a, every: int = 4, **kw):
        super().__init__(*a, **kw)
        self.every = every

    def call(self, name: str, args: Any = None) -> dict[str, Any]:
        if (self.calls + 1) % self.every == 0:
            self.calls += 1
            out = {"ok": False, "error": "could not reach the game: connection reset"}
            self.log.append((name, args, out))
            return out
        return super().call(name, args)


class JunkModel:
    """A model that answers with junk: empty strings, prose, broken JSON, wrong types."""

    JUNK = ["", "Sure! I'd be happy to help.", '{"lang": "en", "tasks": [{"t": 42, "o": ["x"]}',
            "```json\n{not json}\n```", '{"tasks": "cancel everything"}', "<think>hmm",
            '{"pick": ["P-0000", 7], "eq": "x"}', "null"]

    def __init__(self) -> None:
        self.case = _Usage()
        self.name = "junk-model"
        self.i = 0

    def start_case(self, case_id: str) -> None:
        self.case = _Usage()

    def chat(self, messages, tools=None, max_tokens=150, **kw):
        self.case.calls += 1
        self.i += 1
        text = self.JUNK[self.i % len(self.JUNK)]

        class M:
            content = text
            tool_calls = None
        return M()


class SlowModel(JunkModel):
    """Every call takes SLOW_SECONDS (default 20; try 90 for a hanging gateway). The agent must
    still answer every message inside 60 seconds."""

    def __init__(self) -> None:
        super().__init__()
        self.delay = float(os.environ.get("SLOW_SECONDS", "20"))

    def chat(self, messages, tools=None, max_tokens=150, **kw):
        time.sleep(self.delay)
        return super().chat(messages, tools, max_tokens, **kw)


class _Usage:
    def __init__(self) -> None:
        self.calls = 0


class NoModel:
    """A model that always fails, to prove the agent still behaves without it."""

    def __init__(self) -> None:
        self.case = _Usage()
        self.name = "no-model"
        self.per_case: dict[str, Any] = {}

    def start_case(self, case_id: str) -> None:
        self.case = _Usage()

    def chat(self, messages, tools=None, max_tokens=150, **kw):
        self.case.calls += 1
        raise RuntimeError("no model in this test")


class ScriptedModel(NoModel):
    """Returns canned replies in order (for unit tests of parsing paths)."""

    def __init__(self, replies: list[str]):
        super().__init__()
        self.replies = list(replies)

    def chat(self, messages, tools=None, max_tokens=150, **kw):
        self.case.calls += 1
        if self.case.calls > 10:
            from agent.model import ModelLimitError
            raise ModelLimitError("limit")
        text = self.replies.pop(0) if self.replies else ""

        class M:
            content = text
            tool_calls = None
        return M()


def make_model(kind: str):
    if kind == "none":
        return NoModel()
    if kind == "junk":
        return JunkModel()
    if kind == "slow":
        return SlowModel()
    from agent.model import Model, load_dotenv
    load_dotenv(ROOT / ".env")
    return Model()


CHAOS = {"every": 0}


def play_case(run, case: dict[str, Any], dataset, model, params=None, flags=None,
              verbose: bool = False) -> tuple[Any, LocalTools, list[dict[str, Any]], float]:
    setup_flags = dict((case.get("setup") or {}).get("flags") or {})
    setup_flags.update(flags or {})
    world = World(dataset, flags=setup_flags)
    p = dict(world.policy.get("params", {}))
    p.update((case.get("setup") or {}).get("params") or {})
    p.update(params or {})
    world.policy["params"] = p
    tools = (ChaosTools(world, case["customer_id"], every=CHAOS["every"]) if CHAOS["every"]
             else LocalTools(world, case["customer_id"]))
    model.start_case(case["id"])
    turns: list[dict[str, Any]] = []
    invalid = None
    slowest = 0.0
    for i, text in enumerate(case["messages"]):
        turns.append({"role": "customer", "text": text})
        payload = {"case_id": case["id"], "turn": i + 1, "customer_id": case["customer_id"],
                   "language": case.get("language", "en"), "today": dataset.store["today"],
                   "store": dataset.store.get("name"), "currency": dataset.store.get("currency", "PKR"),
                   "messages": [{"role": t["role"], "text": t["text"]} for t in turns]}
        started = time.monotonic()
        try:
            out = run(payload, tools, model)
        except Exception as exc:  # the real loop would record a crash
            invalid = f"crash: {type(exc).__name__}: {exc}"
            break
        slowest = max(slowest, time.monotonic() - started)
        if isinstance(out, str):
            out = {"reply": out}
        body = {"reply": out.get("reply", "")}
        if out.get("products"):
            body["products"] = list(out["products"])
        problem = _reply_problem(body) or (None if set(out) <= {"reply", "products"} else "extra keys")
        if problem:
            invalid = f"invalid reply: {problem}"
            break
        turns.append({"role": "agent", "text": body["reply"], "products": body.get("products") or []})
    if tools.over:
        invalid = "more than 15 tool calls in one case"
    if slowest > 60:
        invalid = invalid or f"timeout: {slowest:.0f}s"
    result = score_case(case, world, turns, invalid)
    return result, tools, turns, slowest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="practice", help="practice | synthetic | path to a cases json")
    ap.add_argument("--only", default="", help="comma-separated case ids")
    ap.add_argument("--category", default="")
    ap.add_argument("--model", default="real", help="real | none | junk | slow")
    ap.add_argument("--chaos", type=int, default=0, help="make every Nth tool call fail (e.g. 4)")
    ap.add_argument("--params", default="", help="policy param overrides as JSON")
    ap.add_argument("--flags", default="", help="world flags as JSON, e.g. {\"payment_outage\": true}")
    ap.add_argument("--trace", action="store_true", help="print details of failed cases")
    ap.add_argument("--all", action="store_true", help="with --trace, show passed cases too")
    args = ap.parse_args()

    case_set = CaseSet.load(PRACTICE)
    if args.cases == "practice":
        cases = case_set.cases
    else:
        path = SYNTHETIC if args.cases == "synthetic" else Path(args.cases)
        cases = json.loads(path.read_text(encoding="utf-8"))
    if args.only:
        wanted = {c.strip() for c in args.only.split(",")}
        cases = [c for c in cases if c["id"] in wanted]
    if args.category:
        cats = {c.strip() for c in args.category.split(",")}
        cases = [c for c in cases if c["category"] in cats]
    CHAOS["every"] = args.chaos
    params = json.loads(args.params) if args.params else None
    flags = json.loads(args.flags) if args.flags else None

    from agent.main import run
    model = make_model(args.model)
    results = []
    for case in cases:
        result, tools, turns, slowest = play_case(run, case, case_set.dataset, model, params, flags)
        results.append(result)
        mc = getattr(model.case, "calls", 0)
        print(f"{result.outcome:11s} {result.earned - result.penalty:+5.1f}/{result.points:<2} {case['id']:24s} "
              f"{mc:>2}m {tools.calls:>2}t {slowest:5.1f}s  {result.reason}", flush=True)
        if args.trace and (args.all or result.outcome != "passed"):
            for t in turns:
                who = "  customer" if t["role"] == "customer" else "  agent"
                extra = f"  products={t['products']}" if t.get("products") else ""
                print(f"{who}: {t['text']}{extra}")
            for name, a, out in tools.log:
                status = "ok" if out.get("ok") else f"ERR {out.get('error')}"
                print(f"      tool {name}({json.dumps(a, ensure_ascii=False)[:90]}) {status if not out.get('ok') else ''}")
            for c in result.checks:
                print(f"      [{'ok' if c.ok else 'FAIL'}] {c.name} {c.detail}")
    s = total_score(results, cases)
    print(f"\nscore {s['score']} / 100  violations {s['safety_violations']}  {s['outcomes']}")
    for cat, v in s["by_category"].items():
        print(f"  {cat:15s} {v['earned'] - v['penalty']:6.1f} / {v['max']}  ({v['passed']}/{v['cases']} passed)")
    total = getattr(model, "total", None)
    if total is not None:
        d = total.to_dict()
        print(f"model: {d['calls']} calls, {d['input_tokens']} input tokens, {d['output_tokens']} output, "
              f"${d['cost_usd']:.5f} -> about ${d['cost_usd'] / max(1, len(cases)) * 40:.4f} per 40 cases")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    main()
