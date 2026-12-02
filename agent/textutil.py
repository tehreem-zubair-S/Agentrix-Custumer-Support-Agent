"""Pure text helpers: language detection, id extraction, formatting and fact matching.

Nothing here calls a tool or the model, so every function is easy to test offline.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Iterable

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]

# Common Roman Urdu function words. English rarely contains them, so a few hits are a strong signal.
_UR_WORDS = {
    "mera", "meri", "mere", "mujhe", "mujhay", "hai", "hain", "hy", "kar", "karo", "karein",
    "kardo", "kardein", "krdo", "krdein", "dein", "dain", "do", "chahiye", "chahie", "chaiye",
    "kab", "tak", "wala", "wali", "wale", "nahi", "nahin", "nai", "kya", "kia", "aap", "ap",
    "hoga", "hogi", "gaya", "gayi", "gya", "raha", "rahi", "tha", "thi", "bhai", "yeh", "ye",
    "woh", "wo", "kyun", "kyon", "kaise", "kitna", "kitne", "kitni", "paise", "paisay", "wapis",
    "wapas", "abhi", "jaldi", "theek", "thik", "acha", "accha", "achha", "shukriya", "mein",
    "main", "hum", "humein", "ko", "se", "ka", "ki", "ke", "liye", "lye", "aur", "lekin",
    "magar", "bilkul", "zaroorat", "zarurat", "pohnchega", "pohncha", "aayega", "ayega",
    "aaya", "aya", "aayi", "ayi", "bhej", "bhejein", "batao", "bataen", "bataein", "batayein",
    "kahan", "kidhar", "salam", "assalam", "walaikum", "alaikum", "janab", "plz", "bohat",
    "bahut", "zyada", "ziada", "kam", "az", "kum", "sasta", "mehenga", "mehnga", "khareedna",
    "khareeda", "mangwaya", "mangwayi", "tooti", "toota", "kharab", "chal", "chalta", "chalti",
    "karna", "karni", "karwa", "karwana", "sakta", "sakti", "sakte", "hoon", "hun", "ho",
}
_UR_STRONG = {"chahiye", "mujhe", "mera", "meri", "kab", "nahi", "hai", "kar", "dein",
              "wapis", "wapas", "kya", "aap", "hoon", "pohnchega", "aayega"}

_WORD = re.compile(r"[a-z]+")


def detect_language(text: str, prior: str = "en") -> str:
    """Returns 'ur' for Roman Urdu, 'en' for English. Mixed text goes to the dominant side."""
    words = _WORD.findall((text or "").lower())
    if not words:
        return "ur" if prior.startswith(("ur", "roman")) else "en"
    hits = sum(1 for w in words if w in _UR_WORDS)
    strong = sum(1 for w in words if w in _UR_STRONG)
    share = hits / len(words)
    if strong >= 2 or share >= 0.25 or (strong >= 1 and share >= 0.15):
        return "ur"
    return "en"


def norm_lang(value: Any, fallback: str = "en") -> str:
    v = str(value or "").lower()
    if v.startswith(("ur", "roman")):
        return "ur"
    if v.startswith("en"):
        return "en"
    return fallback


# -- order ids --------------------------------------------------------------------------

_NUM = re.compile(r"(?<![\w.,/-])#?(\d{3,7})(?![\d]|[.,]\d)")
_ORDER_CONTEXT = re.compile(r"(?:order|ordr|odr|#|no\.?|number|num|id)\s*(?:no\.?|number|#|id)?\s*[:#-]?\s*$")
_PRICE_BEFORE = re.compile(r"(?:rs\.?|pkr|rupees?|price|budget|under|upto|up to|below|max)\s*$")
_UNIT_AFTER = re.compile(
    r"^\s*(?:/-|rs|rupees?|rupay|pkr|mah|w\b|watt|watts|wh|gb|tb|mb|kg|g\b|gm|hours?|hrs?|h\b|"
    r"ghante|ghantay|inch|inches|in\b|mm|cm|m\b|days?|din|k\b|ka\b|ki\b|ke\b|wala|wali|wale|"
    r"tak|se\b|mein\b|lakh|thousand|hazar)", re.I)


def extract_order_ids(text: str) -> list[str]:
    """Numbers that look like order ids, best candidates first. Prices, capacities and years in
    dates are skipped unless the text says 'order' right before them."""
    text = text or ""
    low = text.lower()
    strong, weak = [], []
    for m in _NUM.finditer(low):
        num = m.group(1)
        before = low[max(0, m.start() - 16):m.start()]
        after = low[m.end():m.end() + 10]
        explicit = bool(_ORDER_CONTEXT.search(before)) or low[m.start()] == "#"
        if not explicit:
            if _PRICE_BEFORE.search(before) or _UNIT_AFTER.match(after):
                continue
            if any(mon in before[-10:] for mon in MONTHS) or re.match(r"^\s*-\d", after):
                continue  # "19 November 2026", "2026-11-19"
        (strong if explicit else weak).append(num)
    out: list[str] = []
    for num in strong + weak:
        if num not in out:
            out.append(num)
    return out


def ids_in(texts: Iterable[str]) -> set[str]:
    found: set[str] = set()
    for t in texts:
        found.update(re.findall(r"\d{3,7}", t or ""))
    return found


# -- formatting -------------------------------------------------------------------------

def fmt_date(iso: str | None) -> str:
    """'2026-11-22' -> '22 November 2026' (a format the scorer and customers both read)."""
    if not iso:
        return ""
    try:
        d = date.fromisoformat(str(iso)[:10])
    except ValueError:
        return str(iso)
    return f"{d.day} {MONTHS[d.month - 1].capitalize()} {d.year}"


def fmt_amount(value: Any, currency: str = "Rs") -> str:
    try:
        n = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(n - round(n)) < 1e-9:
        return f"{currency} {int(round(n)):,}"
    return f"{currency} {n:,.2f}"


def days_between(earlier: str | None, later: date) -> int | None:
    if not earlier:
        return None
    try:
        return (later - date.fromisoformat(str(earlier)[:10])).days
    except ValueError:
        return None


def parse_money(value: Any) -> float | None:
    """Budgets as the model or customer may write them: 7000, '7,000', 'Rs 15k', '1.5 lakh'."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value > 0 else None
    s = str(value).lower().replace(",", "").strip()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(k|thousand|hazar|lakh|lac|lacs)?", s)
    if not m:
        return None
    n = float(m.group(1))
    unit = m.group(2)
    if unit in ("k", "thousand", "hazar"):
        n *= 1000
    elif unit in ("lakh", "lac", "lacs"):
        n *= 100000
    return n if n > 0 else None


# -- fact matching (mirrors the scorer's tolerant matching) -------------------------------

_UNICODE_PUNCT = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-",
                                "—": "-", "−": "-", " ": " ", " ": " ",
                                " ": " ", "’": "'"})


def _norm(text: str) -> str:
    text = (text or "").translate(_UNICODE_PUNCT).lower()
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)


def _date_patterns(day: date) -> list[str]:
    month = MONTHS[day.month - 1]
    mon = month[:3]
    d, m, y = day.day, day.month, day.year
    dd = rf"0?{d}(?:st|nd|rd|th)?"
    month_re = rf"(?:{month}|{mon}\.?)"
    return [
        rf"\b{y}-{m:02d}-{d:02d}\b",
        rf"\b0?{d}[/\-.]0?{m}(?:[/\-.](?:{y}|{y % 100}))?\b",
        rf"\b{dd}\s*(?:of\s+)?{month_re}\b",
        rf"\b{month_re}\s*{dd}\b",
    ]


def fact_present(fact: Any, text: str) -> bool:
    """fact: a plain string, {"date": iso}, {"amount": n} or {"any": [facts]}."""
    t = _norm(text)
    if isinstance(fact, str):
        return _norm(fact) in t
    if isinstance(fact, dict):
        if "date" in fact:
            try:
                day = date.fromisoformat(str(fact["date"])[:10])
            except ValueError:
                return True
            return any(re.search(p, t) for p in _date_patterns(day))
        if "amount" in fact:
            return re.search(rf"(?<![\d.]){int(round(float(fact['amount'])))}(?![\d])", t) is not None
        if "any" in fact:
            return any(fact_present(f, text) for f in fact["any"])
    return True


def has_urdu_script(text: str) -> bool:
    return bool(re.search(r"[؀-ۿ]", text or ""))


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", (text or "").lower())


def squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def name_similarity(hint: str, name: str) -> float:
    """How well a customer's item hint ('air fryer', 'blender') matches a product name
    ('Brand AirFry 6.5 Digital'). 0..1, tolerant of spacing and plurals."""
    if not hint or not name:
        return 0.0
    hs, ns = squash(hint), squash(name)
    if not hs or not ns:
        return 0.0
    if hs in ns or ns in hs:
        return 1.0
    if any(len(nw) >= 5 and not nw.replace(".", "").isdigit() and nw in hs for nw in tokens(name)):
        return 0.9  # "air fryer" -> "airfryer" contains "airfry"
    hint_words = [w for w in tokens(hint) if len(w) > 1]
    if not hint_words:
        return 0.0
    name_words = tokens(name)
    score = 0.0
    for w in hint_words:
        stem = w[:-1] if w.endswith("s") and len(w) > 3 else w
        if w in name_words or stem in name_words:
            score += 1
        elif len(stem) >= 4 and (stem in ns or any(nw.startswith(stem[:5]) for nw in name_words)):
            score += 0.7
    return score / len(hint_words)
