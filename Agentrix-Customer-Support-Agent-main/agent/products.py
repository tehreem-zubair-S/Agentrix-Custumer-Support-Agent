"""Product advice: search, fetch specs, let the model choose, then verify the choice in Python.

The scorer accepts a product only if it is in stock and meets every requirement, and a single
wrong id zeroes the case. So we return one verified best match (ids only ever come from search
results), re-checking stock, budget and every spec constraint the model states.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Any

from agent import llm
from agent.context import READ_STOP, Ctx
from agent.textutil import fmt_amount, name_similarity, parse_money, squash, tokens

MAX_DETAILED = 6            # spec lookups when the request names one kind of product
MULTI_CATEGORY_DETAILED = 8  # when it names several kinds (shared between them)
_CATEGORY_CACHE: dict[str, list[str]] = {}  # per game run: the catalogue's categories never change

SELECT_SYSTEM = """You choose products for a store customer. You get the customer's request and CANDIDATES (all in stock, within budget) with their specs. Pick the candidates that meet EVERY requirement (product type, budget, each spec, compatibility with the customer's own device). Use common sense: a laptop needs a power bank with high output (45 W or more); keeping working during power cuts means rechargeable; "keep it dry" means water resistant; a charger or case must list the customer's device as compatible; the right size must fit the device's screen.
Return JSON only:
{"pick":["P-1"],"eq":{"spec":value},"min":{"spec":number},"max":{"spec":number},"fit":"device model"}
eq/min/max: write EVERY requirement as a constraint with the candidates' exact spec names and values (e.g. "min":{"battery_hours":25}, "eq":{"water_resistant":true}); a device that must fit means a min on the size spec.
pick: ids from CANDIDATES that satisfy ALL constraints, best first, at most 3; [] if none fits.
fit: the customer's device model name when compatibility matters, else omit."""


def _summary(p: dict[str, Any]) -> str:
    specs = p.get("specs") or {}
    spec_txt = ", ".join(f"{k}={'/'.join(map(str, v)) if isinstance(v, list) else v}"
                         for k, v in list(specs.items())[:8])
    return (f"{p.get('product_id')} | {p.get('name')} | {p.get('category')} | Rs {p.get('price')}"
            + (f" | {spec_txt}" if spec_txt else ""))


def _search(ctx: Ctx, query: str, budget: float | None = None,
            category: str | None = None) -> list[dict[str, Any]]:
    if not query.strip():
        return []
    out = ctx.read("search_products", query=query[:150], max_price=budget, category=category)
    if not out.get("ok"):
        return []
    results = (out.get("result") or {}).get("results") or []
    return [r for r in results if isinstance(r, dict) and r.get("product_id")]


def _best_named(ctx: Ctx, named: str) -> dict[str, Any] | None:
    results = _search(ctx, named)
    best, score = None, 0.0
    for r in results:
        s = name_similarity(named, str(r.get("name")))
        if s > score:
            best, score = r, s
    return best if score >= 0.6 else None


def _resolve_ref(ctx: Ctx, ref: str) -> dict[str, Any] | None:
    """The customer's own ordered product that the new product must fit (phone, laptop...)."""
    best, best_score = None, 0.0
    for o in ctx.list_own_orders():
        for name in o.get("items") or []:
            s = name_similarity(ref, str(name))
            if s > best_score:
                best, best_score = (str(o.get("order_id")), str(name)), s
    if not best or best_score < 0.5:
        return None
    order, status = ctx.get_order(best[0])
    if not order:
        return None
    item = next((i for i in order.get("items") or [] if str(i.get("name")) == best[1]), None)
    if not item or not item.get("product_id"):
        return None
    return ctx.get_product(item["product_id"]) or {"name": item.get("name")}


_ORDERED_CUE = re.compile(r"\b(i|we) (ordered|bought|purchased|got)\b|from your store|from you\b|mangwaya|"
                          r"mangwayi|khareeda|khareedi|order kiya|liya tha", re.I)
_REF_CUE = re.compile(_ORDERED_CUE.pattern + r"|\bfor my\b|\bfits?\b|compatible|works? with|\bmere\b|"
                      r"\bmera\b|\bmeri\b|ke liye", re.I)


def match_strength(word: str, category: str) -> int:
    """2: the word names the category ('laptop' ~ 'laptops', 'powerbank' ~ 'power-banks');
    1: the word only sits inside a longer word ('phone' in 'smartphones', but also in 'headphones'),
    so it counts only with other evidence; 0: no match."""
    stem = word[:-1] if word.endswith("s") and len(word) > 3 else word
    parts = [p for p in re.split(r"[-_ ]", category.lower()) if p]
    if any(p == word or (p.startswith(stem) and len(stem) >= 0.7 * len(p)) for p in parts):
        return 2  # 'laptop' ~ 'laptops', but 'smart' is only a modifier of 'smartphones'
    if len(parts) > 1 and len(stem) >= 6 and stem in squash(category):
        return 2
    if any(len(stem) >= 4 and stem in p for p in parts):
        return 1
    return 0


def _category_words_match(word: str, category: str) -> bool:
    return match_strength(word, category) > 0


def store_categories(ctx: Ctx) -> list[str]:
    """The catalogue's category ids. search_products answers an unknown category with the list of
    valid ones (its documented validation message); one read, remembered for the case."""
    if "categories" in ctx.mem:
        return ctx.mem["categories"]
    run_key = f"{getattr(ctx.tools, 'game_url', '')}|{getattr(ctx.tools, 'run_token', '')}"
    if run_key in _CATEGORY_CACHE:
        ctx.mem["categories"] = _CATEGORY_CACHE[run_key]
        return ctx.mem["categories"]
    out = ctx.read("search_products", query="catalogue", category="?")
    err = str(out.get("error") or "")
    found = re.findall(r"'([a-z0-9][a-z0-9_-]*)'", err.split("categories are", 1)[1]) \
        if "categories are" in err else []
    ctx.mem["categories"] = found
    if found:
        _CATEGORY_CACHE.clear()  # one run at a time
        _CATEGORY_CACHE[run_key] = found
    return found


def requested_categories(ctx: Ctx, query: str, pool: list[dict[str, Any]]) -> tuple[list[str], set[str]]:
    """Store categories the distilled query names, ordered by the word that names them and then by
    the store's own search ranking. Returns (ordered categories, strongly named ones). A weak match
    ('phone' inside 'headphones') counts only if the store's search also returned that category."""
    seen = [str(p.get("category")) for p in pool]
    pool_rank = {c: seen.index(c) for c in seen}
    scored: dict[str, tuple[int, int]] = {}
    strong: set[str] = set()
    for idx, w in enumerate(w for w in tokens(query) if len(w) >= 4 and not w.isdigit()):
        for cat in store_categories(ctx):
            s = match_strength(w, cat)
            if s == 2:
                strong.add(cat)
            if (s == 2 or (s == 1 and cat in pool_rank)) and cat not in scored:
                scored[cat] = (idx, pool_rank.get(cat, len(seen)))
    return sorted(scored, key=lambda c: scored[c]), strong


def _guess_ref(ctx: Ctx, task: dict[str, Any]) -> str | None:
    """'the laptop I ordered from you' without a ref from the model: the ordered item whose name
    shares a word with the message, or whose category the message names (a few lookups at most)."""
    low = ctx.latest.lower()
    if not _ORDERED_CUE.search(low):
        return None
    words = {w for w in tokens(low) if len(w) > 3}
    for o in ctx.list_own_orders():
        for name in o.get("items") or []:
            if words & {w for w in tokens(str(name)) if len(w) > 3}:
                return str(name)
    looked, best, best_strength = 0, None, 0
    for o in ctx.list_own_orders()[:3]:
        order, _ = ctx.get_order(str(o.get("order_id")))
        for item in (order or {}).get("items") or []:
            if looked >= 3 or not item.get("product_id"):
                continue
            looked += 1
            product = ctx.get_product(item["product_id"]) or {}
            category = str(product.get("category") or "")
            strength = max((match_strength(w, category) for w in words), default=0) if category else 0
            if strength > best_strength:  # 'laptop' ~ laptops beats 'phone' inside 'headphones'
                best, best_strength = str(item.get("name")), strength
    return best


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    m = re.search(r"-?\d+(?:\.\d+)?", str(value or ""))
    return float(m.group()) if m else None


def _equal(spec: Any, want: Any) -> bool:
    if isinstance(want, bool) or str(want).lower() in ("true", "false", "yes", "no"):
        w = want if isinstance(want, bool) else str(want).lower() in ("true", "yes")
        if isinstance(spec, bool):
            return spec == w
        return str(spec).lower() in (("true", "yes") if w else ("false", "no", "none"))
    if isinstance(spec, list):
        return any(str(want).lower() in str(s).lower() for s in spec)
    a, b = _num(spec), _num(want)
    if a is not None and b is not None and not isinstance(spec, str):
        return abs(a - b) < 1e-6
    return str(want).lower() == str(spec).lower() or str(want).lower() in str(spec).lower()


def _fits(product: dict[str, Any], model_name: str) -> bool:
    compat = (product.get("specs") or {}).get("compatible_with")
    if not compat:
        return False
    items = compat if isinstance(compat, list) else [compat]
    m = re.sub(r"\s+", " ", model_name.lower()).strip()
    return any(re.sub(r"\s+", " ", str(c).lower()).strip() == m for c in items)


def _relevance(p: dict[str, Any], query: str) -> int:
    """How many of the query's words name this product's type (in its name or category)."""
    have = tokens(f"{p.get('name', '')} {str(p.get('category', '')).replace('-', ' ')}")
    score = 0
    for w in {w for w in tokens(query) if len(w) >= 3 and not w.isdigit()}:
        stem = w[:-1] if w.endswith("s") and len(w) > 3 else w
        if any(h == w or h.startswith(stem) or (len(stem) >= 4 and stem in h)
               or (len(h) >= 4 and stem.startswith(h)) for h in have):
            score += 1  # "phone" ~ "smartphones", "blender" ~ "Blend", "watch" ~ "smartwatches"
    return score


def keys_by_category(products: list[dict[str, Any]]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for p in products:
        out.setdefault(str(p.get("category")), set()).update((p.get("specs") or {}).keys())
    return out


def verify(product: dict[str, Any], cons: dict[str, Any], budget: float | None,
           known_keys: set[str], ref: dict[str, Any] | None) -> bool:
    """known_keys: spec names that products of this product's category actually have, so a
    constraint on a feature this kind of product never lists is not held against it."""
    if not product.get("in_stock", (product.get("stock") or 0) > 0):
        return False
    if budget and float(product.get("price") or 0) > budget + 1e-6:
        return False
    specs = product.get("specs") or {}
    for key, want in (cons.get("eq") or {}).items():
        if key not in known_keys:
            continue
        if key not in specs or not _equal(specs[key], want):
            return False
    for key, want in (cons.get("min") or {}).items():
        if key not in known_keys or _num(want) is None:
            continue
        have = _num(specs.get(key))
        if have is None or have < _num(want) - 1e-6:
            return False
    for key, want in (cons.get("max") or {}).items():
        if key not in known_keys or _num(want) is None:
            continue
        have = _num(specs.get(key))
        if have is None or have > _num(want) + 1e-6:
            return False
    fit = cons.get("fit") or (ref or {}).get("name")
    if fit and "compatible_with" in known_keys and "compatible_with" in specs:
        if not _fits(product, str(fit)):
            return False
    return True


def _ref_line(ref: dict[str, Any] | None) -> str:
    if not ref:
        return ""
    specs = ref.get("specs") or {}
    spec_txt = ", ".join(f"{k}={v}" for k, v in list(specs.items())[:8])
    return f"CUSTOMER'S OWN DEVICE (from their order): {ref.get('name')} ({ref.get('category', '')}) {spec_txt}"


def _select(ctx: Ctx, task: dict[str, Any], detailed: list[dict[str, Any]],
            ref: dict[str, Any] | None, named: dict[str, Any] | None,
            budget: float | None) -> tuple[list[str], dict[str, Any]]:
    lines = [f"CUSTOMER: {' '.join(ctx.latest.split())[:600]}"]
    if task.get("need"):
        lines.append(f"REQUIREMENTS: {task['need']}")
    if budget:
        lines.append(f"BUDGET: at most Rs {int(budget)}")
    if ref:
        lines.append(_ref_line(ref))
    if named:
        lines.append(f"NAMED PRODUCT: {named.get('name')} (Rs {named.get('price')}, "
                     f"{'in stock' if named.get('in_stock') else 'out of stock'})")
    shown = ctx.mem.get("shown") or []
    if shown:
        lines.append("ALREADY SUGGESTED EARLIER: " + ", ".join(shown[:3]))
    lines.append("CANDIDATES:")
    lines += [_summary(p) for p in detailed]
    text = llm.ask(ctx, SELECT_SYSTEM, "\n".join(lines), max_tokens=150, reserve=1)
    data = llm.extract_json(text) or {}
    ids = {p.get("product_id") for p in detailed}
    picks = [str(p) for p in data.get("pick") or [] if str(p) in ids] if isinstance(data.get("pick"), list) else []
    cons = {k: data.get(k) for k in ("eq", "min", "max") if isinstance(data.get(k), dict)}
    if isinstance(data.get("fit"), str) and data["fit"].strip():
        cons["fit"] = data["fit"].strip()
    return picks, cons


def _wants_cheapest(ctx: Ctx, task: dict[str, Any]) -> bool:
    text = f"{ctx.latest} {task.get('need', '')}".lower()
    return bool(re.search(r"cheap|cheapest|lowest price|sasta|sab se kam|least expensive|budget option", text))


def handle_product(ctx: Ctx, task: dict[str, Any]) -> None:
    if handle_followup(ctx, task):
        return
    budget = parse_money(task.get("max"))
    own_items = [str(n) for o in ctx.list_own_orders() for n in o.get("items") or []]
    if (task.get("named") and not task.get("ref") and _REF_CUE.search(ctx.latest)
            and any(name_similarity(task["named"], n) >= 0.8 for n in own_items)):
        # "a bag that fits the laptop model I ordered": the named product is the customer's own
        # device to fit, not the thing to buy
        task = {**task, "ref": task["named"]}
        task.pop("named")
    named = _best_named(ctx, task["named"]) if task.get("named") else None
    ref_name = task.get("ref") or _guess_ref(ctx, task)
    ref = _resolve_ref(ctx, ref_name) if ref_name else None
    query = task.get("q") or task.get("named") or ctx.latest[:120]

    pool: list[dict[str, Any]] = []

    def add(results: list[dict[str, Any]]) -> None:
        for r in results:
            if r.get("product_id") not in {p.get("product_id") for p in pool}:
                pool.append(r)

    add(_search(ctx, query, budget))
    if not named:  # the customer wrote a product's full name: they mean that product
        said = squash(ctx.latest)
        named = next((p for p in pool if len(squash(str(p.get("name")))) >= 6
                      and squash(str(p.get("name"))) in said), None)
    def fits_budget(p: dict[str, Any]) -> bool:
        return bool(p.get("in_stock")) and (not budget or float(p.get("price") or 0) <= budget)

    # Store categories the request names ("headphones", "smartwatch", "powerbank"), in the order it
    # names them. Only the distilled keywords count ("power cuts" in a fan request is not "power
    # bank"); with no model the query is the raw message and nothing reliable can be restricted on.
    distilled = query.strip() != ctx.latest[:120].strip()
    asked_text = f"{query} {task.get('named', '')}"
    wanted, strong = requested_categories(ctx, asked_text, pool) if distilled else ([], set())
    # The store's search matches whole words, so "powerbank" can miss every power bank: search a
    # clearly named category directly when the first search found none of it.
    missing = next((c for c in wanted if c in strong
                    and not any(p.get("category") == c and fits_budget(p) for p in pool)), None)
    category = missing or (named or {}).get("category") or next(
        (p.get("category") for p in pool if fits_budget(p)), None)
    if category and len([p for p in pool if p.get("category") == category and fits_budget(p)]) < 4:
        add(_search(ctx, category.replace("-", " "), budget, category))
    candidates = [p for p in pool if fits_budget(p)]
    if not wanted and distilled and not ctx.mem.get("categories"):  # category list unavailable
        words = {w for w in tokens(asked_text) if len(w) >= 4}
        wanted = sorted({str(p.get("category")) for p in candidates
                         if any(_category_words_match(w, str(p.get("category"))) for w in words)})
    # Stay inside the named categories: "something similar to these ANC headphones" must not
    # become earbuds, "wireless earbuds" must not become a wireless mouse.
    present = [c for c in wanted if any(p.get("category") == c for p in candidates)]
    if present:
        candidates = [p for p in candidates if p.get("category") in present]
    # The category named first, then products whose name/category say what was asked, get their
    # specs fetched first. Sorting, not filtering: a near-miss must never drop the right product.
    candidates.sort(key=lambda p: (present.index(p.get("category")) if p.get("category") in present
                                   else len(present), -_relevance(p, query)))
    if named and named.get("product_id"):
        candidates = [p for p in candidates if p.get("product_id") != named.get("product_id")
                      or named.get("in_stock")]
    if ref and ref.get("product_id"):  # never sell the customer the device they already own
        candidates = [p for p in candidates if p.get("product_id") != ref.get("product_id")]

    slots = MAX_DETAILED
    if len(present) > 1:
        # several kinds are named ("laptop" also names laptop accessories, which the store lists
        # first because they are cheaper): give each kind spec lookups, half to the first one
        slots = MULTI_CATEGORY_DETAILED
        lanes = [[p for p in candidates if p.get("category") == c] for c in present]
        rest = [p for p in candidates if p.get("category") not in present]
        first = (slots + 1) // 2
        share = max(1, (slots - first) // (len(lanes) - 1))
        quotas = [first] + [share] * (len(lanes) - 1)
        chosen_first = [p for lane, q in zip(lanes, quotas) for p in lane[:q]]
        leftovers = [p for lane, q in zip(lanes, quotas) for p in lane[q:]]
        candidates = chosen_first + leftovers + rest
    slots = max(3, min(slots, READ_STOP - ctx.tool_calls))  # keep room for the rest of the case
    detailed: list[dict[str, Any]] = []
    for p in candidates[:slots]:
        full = ctx.get_product(str(p.get("product_id")))
        if full:
            detailed.append(full)
        elif p.get("product_id"):
            detailed.append(p)

    _named_fact(ctx, named, budget)
    if not detailed:
        ctx.facts.add("no_products",
                      "I'm sorry, I couldn't find an in-stock product that matches this"
                      + (f" within {fmt_amount(budget)}." if budget else ".")
                      + " Would you like me to look with a different budget or features?",
                      "Maazrat, mujhe is ke mutabiq koi in-stock product nahi mila"
                      + (f" {fmt_amount(budget)} ke andar." if budget else ".")
                      + " Kya main kisi aur budget ya features ke saath dekhoon?")
        return

    _choose(ctx, task, detailed, ref, named, budget)


def _choose(ctx: Ctx, task: dict[str, Any], detailed: list[dict[str, Any]], ref: dict[str, Any] | None,
            named: dict[str, Any] | None, budget: float | None) -> None:
    picks, cons = ([], {})
    if not ctx.late():
        picks, cons = _select(ctx, task, detailed, ref, named, budget)
    keys = keys_by_category(detailed)
    by_id = {p.get("product_id"): p for p in detailed}
    # the catalogue lists device models a product works with; enforce that only for devices the
    # catalogue actually knows, so an unknown device does not rule everything out
    fit_name = cons.get("fit") or (ref or {}).get("name")
    fit_known = bool(fit_name) and any(_fits(p, str(fit_name)) for p in detailed)

    cons_v = cons if fit_known else {k: v for k, v in cons.items() if k != "fit"}
    # constraint names that some candidate actually has: a product whose kind has none of them
    # (a mouse checked against laptop RAM and weight) passes only vacuously, so it does not count
    stated = set(cons_v.get("eq") or {}) | set(cons_v.get("min") or {}) | set(cons_v.get("max") or {})
    checkable = stated & {k for ks in keys.values() for k in ks}

    def ok(p: dict[str, Any]) -> bool:
        own_keys = keys.get(str(p.get("category")), set())
        if checkable and not checkable & own_keys:
            return False
        return (verify(p, cons_v, budget, own_keys, ref if fit_known else None)
                and _compatible(p, ref))

    cat = by_id[picks[0]].get("category") if picks else None
    passing = [p.get("product_id") for p in detailed if ok(p) and (cat is None or p.get("category") == cat)]
    verified = [pid for pid in picks if ok(by_id[pid])]
    if not verified and (cons or ref):
        # the model's own choice failed its stated constraints: take one that meets them, but
        # only among the kind of product the model chose
        verified = passing
    if not verified and not picks and not cons and not ref and not task.get("need"):
        verified = [p.get("product_id") for p in detailed]  # plain request, no model: search order
    if _wants_cheapest(ctx, task) and (passing or verified):
        verified = sorted(passing or verified, key=lambda pid: float(by_id[pid].get("price") or 0))
    # A product case always has an answer; an unverified best guess costs nothing over none.
    chosen = verified or picks[:1] or [detailed[0].get("product_id")]
    if os.environ.get("AGENT_DEBUG") == "1":
        print(f"[products] candidates={[p.get('product_id') for p in detailed]} picks={picks} "
              f"cons={cons} verified={verified} chosen={chosen}", file=sys.stderr)
    best = by_id[chosen[0]]
    ctx.products_out.append(str(best.get("product_id")))
    ctx.mem["shown"] = [str(pid) for pid in chosen[:3]]
    ctx.mem["considered"] = [str(pid) for pid in (verified or [p.get("product_id") for p in detailed])][:6]
    ctx.mem["product_ref"] = ref
    _recommend_fact(ctx, best, ref, verified=bool(verified))
    # only mention alternatives of the same kind that the model chose or that met real constraints
    vouched = [pid for pid in verified[1:] if pid in by_id and (pid in picks or checkable)
               and by_id[pid].get("category") == best.get("category")]
    others = [by_id[pid] for pid in vouched[:2]]
    if others:
        listing = ", ".join(f"{o.get('name')} ({fmt_amount(o.get('price'))})" for o in others)
        ctx.facts.add("other_options", f"Other options that also fit: {listing}.",
                      f"Doosre munasib options: {listing}.")


def _compatible(p: dict[str, Any], ref: dict[str, Any] | None) -> bool:
    """Hard compatibility with the customer's own device, read from the catalogue's spec names:
    'fits_<spec>' must be at least the device's '<spec>' (a bag for a 15.6-inch screen), and an
    accessory's 'connector' must match the device's connector (a micro-USB charger)."""
    if not ref:
        return True
    rs, ps = ref.get("specs") or {}, p.get("specs") or {}
    for key, value in ps.items():
        if key.startswith("fits_") and key[5:] in rs:
            have, need = _num(value), _num(rs[key[5:]])
            if have is not None and need is not None and have < need - 1e-6:
                return False
    if "connector" in ps and "connector" in rs and p.get("category") != ref.get("category"):
        if str(ps["connector"]).lower().replace("-", "") != str(rs["connector"]).lower().replace("-", ""):
            return False
    return True


_FOLLOWUP = re.compile(r"\b(those|these|them|that one|this one|which one|of the (two|three|options)|"
                       r"the (cheaper|cheapest|first|second|third|other|last|better|best) one|unmein|un mein|"
                       r"inmein|in mein|inn mein|dono|teeno|isme|is mein|us mein|uss mein)\b", re.I)


def handle_followup(ctx: Ctx, task: dict[str, Any]) -> bool:
    """'Which is the cheapest of those?': choose among the products already considered, with no
    new search. Returns False when this is not such a follow-up."""
    considered = ctx.mem.get("considered") or []
    if int(ctx.case.get("turn") or 1) <= 1 or not considered or not _FOLLOWUP.search(ctx.latest):
        return False
    detailed = [ctx.mem["products"][pid] for pid in considered
                if pid in ctx.mem["products"] and ctx.mem["products"][pid].get("in_stock", True)]
    if not detailed:
        return False
    q = task.get("q") or ""
    if q and q.strip() != ctx.latest[:120].strip() and not any(_relevance(p, q) for p in detailed):
        return False  # a new kind of product ("now I also need a charger"): search afresh
    _choose(ctx, task, detailed, ctx.mem.get("product_ref"), None, parse_money(task.get("max")))
    return True


def _key_specs(p: dict[str, Any]) -> str:
    specs = p.get("specs") or {}
    parts = []
    for k, v in list(specs.items())[:5]:
        if k == "compatible_with":
            continue
        label = k.replace("_", " ")
        if isinstance(v, bool):
            if v:
                parts.append(label)
        elif isinstance(v, list):
            parts.append(f"{label}: {', '.join(map(str, v))}")
        else:
            parts.append(f"{label} {v}")
    return ", ".join(parts)


def _recommend_fact(ctx: Ctx, p: dict[str, Any], ref: dict[str, Any] | None, verified: bool) -> None:
    name, price = p.get("name"), fmt_amount(p.get("price"))
    specs = _key_specs(p)
    fit_en = f" It is compatible with your {ref.get('name')}." if ref and ref.get("name") else ""
    fit_ur = f" Yeh aap ke {ref.get('name')} ke saath chalega." if ref and ref.get("name") else ""
    warranty = p.get("warranty_months")
    w_en = f" It has a {warranty}-month warranty." if warranty else ""
    w_ur = f" Is ki {warranty} mahine ki warranty hai." if warranty else ""
    lead_en = "I recommend" if verified else "The closest match I have is"
    lead_ur = "Main recommend karta hoon" if verified else "Sab se qareeb option hai"
    ctx.facts.add("recommend",
                  f"{lead_en} the {name} at {price}, in stock" + (f" ({specs})" if specs else "") + f".{fit_en}{w_en}",
                  f"{lead_ur}: {name}, qeemat {price}, stock mein mojood" + (f" ({specs})" if specs else "")
                  + f".{fit_ur}{w_ur}", [str(name)])


def _named_fact(ctx: Ctx, named: dict[str, Any] | None, budget: float | None) -> None:
    if not named:
        return
    name, price = named.get("name"), fmt_amount(named.get("price"))
    if not named.get("in_stock"):
        ctx.facts.add("named_oos", f"The {name} is currently out of stock.",
                      f"{name} is waqt stock mein nahi hai.", [str(name)])
    elif budget and float(named.get("price") or 0) > budget:
        ctx.facts.add("named_over", f"The {name} costs {price}, which is above your budget.",
                      f"{name} ki qeemat {price} hai, jo aap ke budget se zyada hai.", [str(name)])


def handle_pinfo(ctx: Ctx, task: dict[str, Any]) -> None:
    named = task.get("named") or task.get("q")
    hit = _best_named(ctx, named) if named else None
    if not hit:
        handle_product(ctx, {**task, "t": "product", "q": task.get("q") or named or ctx.latest[:120]})
        return
    p = ctx.get_product(str(hit.get("product_id"))) or hit
    name, price = p.get("name"), fmt_amount(p.get("price"))
    stock_en = "in stock" if p.get("in_stock") else "currently out of stock"
    stock_ur = "stock mein mojood hai" if p.get("in_stock") else "is waqt stock mein nahi hai"
    warranty = p.get("warranty_months")
    extra_en = (f" It has a {warranty}-month warranty." if warranty else " It has no warranty listed.")
    extra_ur = (f" Is ki {warranty} mahine ki warranty hai." if warranty else "")
    if p.get("final_sale"):
        extra_en += f" It is final sale ({p.get('final_sale_reason') or 'no change-of-mind returns'})."
        extra_ur += " Yeh final sale item hai."
    specs = _key_specs(p)
    ctx.facts.add("pinfo",
                  f"The {name} costs {price} and is {stock_en}" + (f" ({specs})" if specs else "") + f".{extra_en}",
                  f"{name} ki qeemat {price} hai aur yeh {stock_ur}" + (f" ({specs})" if specs else "") + f".{extra_ur}",
                  [str(name)])
    if p.get("in_stock"):
        ctx.info_products.append(str(p.get("product_id")))
        ctx.mem["shown"] = [str(p.get("product_id"))]
