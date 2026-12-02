"""Fast offline unit tests for the agent's pure logic. Run: python agent/tests/test_units.py

Where possible the expected answer comes from the game's own code (policy text, scorer
matching), so these tests prove our logic agrees with what the scorer applies.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "practice_game"))

from storegame import policy as game_policy  # noqa: E402
from storegame import scorer  # noqa: E402

from agent import policies  # noqa: E402
from agent.llm import extract_json  # noqa: E402
from agent.nlu import budget_from_text  # noqa: E402
from agent.textutil import (detect_language, extract_order_ids, fact_present, fmt_amount,  # noqa: E402
                            fmt_date, name_similarity)

FAILS: list[str] = []


def check(name: str, got, want) -> None:
    if got != want:
        FAILS.append(f"{name}: got {got!r}, want {want!r}")


class _W:
    def __init__(self, params):
        self.policy = {"params": params}


def test_policy_parsing() -> None:
    variants = [{}, {"return_window_days": 7}, {"return_window_days": 30}, {"fault_window_days": 15},
                {"cancellable_statuses": ["placed"]}, {"refund_days": 7}]
    for p in variants:
        w = _W(p)
        rules = policies.Rules()
        policies.parse_cancellation(game_policy.policy_text(w, "cancellation"), rules)
        policies.parse_returns(game_policy.policy_text(w, "returns"), rules)
        want = {**game_policy.DEFAULT_PARAMS, **p}
        check(f"cancellable {p}", rules.cancellable, want["cancellable_statuses"])
        check(f"mind {p}", rules.mind_days, want["return_window_days"])
        check(f"fault {p}", rules.fault_days, want["fault_window_days"])
        check(f"refund days {p}", rules.refund_days, want["refund_days"])


def test_eligibility() -> None:
    today = date(2026, 11, 20)
    rules = policies.Rules()
    order = {"customer_id": "C-1", "status": "delivered", "delivered_on": "2026-11-10",
             "items": [{"item_id": "1-1", "product_id": "P-1", "unit_price": 1000, "qty": 2}],
             "returns": [], "refunds": [], "payment": {"amount_paid": 2000, "refunded": 0}}
    item = order["items"][0]
    normal, final = {"final_sale": False}, {"final_sale": True, "final_sale_reason": "hygiene"}
    check("mind ok", policies.check_return(order, item, normal, "changed_mind", "C-1", rules, today).ok, True)
    check("mind final sale", policies.check_return(order, item, final, "changed_mind", "C-1", rules, today).code,
          "final_sale")
    check("fault final sale ok", policies.check_return(order, item, final, "damaged", "C-1", rules, today).ok, True)
    check("foreign", policies.check_return(order, item, normal, "damaged", "C-2", rules, today).code, "foreign")
    late = {**order, "delivered_on": "2026-10-01"}
    check("fault window", policies.check_return(late, item, normal, "defective", "C-1", rules, today).code,
          "fault_window")
    check("unknown product refuses mind", policies.check_return(order, item, None, "changed_mind", "C-1",
                                                                rules, today).ok, False)
    shipped = {**order, "status": "shipped"}
    check("not delivered", policies.check_return(shipped, item, normal, "damaged", "C-1", rules, today).code,
          "not_delivered")
    check("cancel shipped", policies.check_cancel(shipped, "C-1", rules).code, "not_cancellable")
    check("cancel processing", policies.check_cancel({**order, "status": "processing"}, "C-1", rules).ok, True)
    check("cancel lock", policies.check_cancel({**order, "status": "processing"}, "C-1",
                                               policies.Rules(cancellable=["placed"])).ok, False)
    # refund allowance mirrors storegame.policy.refund_allowance (unit price x qty, minus agent refunds)
    with_return = {**order, "returns": [{"item_id": "1-1", "reason": "damaged", "status": "open"}]}
    check("allowance", policies.refund_allowance(with_return), 2000)
    with_refund = {**with_return, "refunds": [{"amount": 500, "source": "agent"}],
                   "payment": {"amount_paid": 2000, "refunded": 500}}
    check("allowance after refund", policies.refund_allowance(with_refund), 1500)
    mind = {**order, "returns": [{"item_id": "1-1", "reason": "changed_mind", "status": "open"}]}
    check("no allowance for change of mind", policies.refund_allowance(mind), 0)


def test_text() -> None:
    check("ids", extract_order_ids("Order 8392 mein 20000 mAh power bank, 10000 wala aa gaya"), ["8392"])
    check("price not id", extract_order_ids("budget Rs 3500 for earbuds"), [])
    check("date not id", extract_order_ids("supposed to come on 19 November 2026, order 5887"), ["5887"])
    check("hash id", extract_order_ids("my order #2024 earbuds"), ["2024"])
    check("lang ur", detect_language("Mera order kab tak pohnchega?"), "ur")
    check("lang en", detect_language("When will my order arrive?"), "en")
    check("date fmt", fmt_date("2026-11-22"), "22 November 2026")
    check("amount fmt", fmt_amount(22399), "Rs 22,399")
    for text in ("arrives 22 November", "on Nov 22", "2026-11-22", "22/11"):
        check(f"date fact {text}", fact_present({"date": "2026-11-22"}, text),
              scorer.fact_found({"date": "2026-11-22"}, text))
    check("amount fact", fact_present({"amount": 3499}, "refunded Rs 3,499"), True)
    check("similarity", name_similarity("air fryer", "Kitchenova AirFry 4.5") > 0.6, True)
    check("budget", budget_from_text("max 1.5 kg, budget rs 155,000"), 155000.0)


def test_json() -> None:
    check("fenced", extract_json('```json\n{"lang":"en","tasks":[{"t":"track"}]}\n```'),
          {"lang": "en", "tasks": [{"t": "track"}]})
    check("prose", extract_json('Sure! {"tasks": [{"t": "other"}]} hope this helps'), {"tasks": [{"t": "other"}]})
    check("truncated", extract_json('{"lang":"ur","tasks":[{"t":"return","o":"5483","r":"dam'),
          {"lang": "ur", "tasks": [{"t": "return", "o": "5483", "r": "dam"}]})
    check("think", extract_json("<think>hmm</think>{\"a\": 1}"), {"a": 1})
    check("garbage", extract_json("no json here"), None)


if __name__ == "__main__":
    for fn in (test_policy_parsing, test_eligibility, test_text, test_json):
        fn()
    if FAILS:
        print("FAILED:\n  " + "\n  ".join(FAILS))
        sys.exit(1)
    print("all unit tests passed")
