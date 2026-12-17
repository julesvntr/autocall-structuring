"""Output guards of the site build: pure functions on text or on a folder of metrics, no command line.

The build fails rather than publish anything it cannot trace to a metrics key. Every label is a metrics path written
`<section>:<path>`, as scripts/render_docs.py writes it for `mark`.

  - `mark` / `unmark`: the output of a placeholder is bracketed by two invisible private-use characters; a number between marks was read from an allowlisted key.
  - `untraced_numbers`: numbers outside the marks. `find_raw_leaks`: raw index levels and settlements (the data licence forbids them, see `DENY_PATTERNS`).
  - `find_forbidden`, `find_js_problems`, `find_script_problems`, `find_code_comments`: content a published file may not hold.
"""

from __future__ import annotations

import fnmatch
import json
import math
import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from decimal import Decimal
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

from render_docs import Step

# Marking
# Private-use characters: invisible, and never part of a number or a word. They bracket text read from a metrics key.
MARK_OPEN = ""
MARK_CLOSE = ""
MARKED = re.compile(f"{MARK_OPEN}[^{MARK_OPEN}{MARK_CLOSE}]*{MARK_CLOSE}")


def mark(text: str) -> str:
    return f"{MARK_OPEN}{text}{MARK_CLOSE}"


def unmark(text: str) -> str:
    return text.replace(MARK_OPEN, "").replace(MARK_CLOSE, "")


# Patterns
# fnmatch patterns on the label `<section>:<path>`, list indexes written `[*]`. They cover every metrics path that holds an
# index level, a settlement or a free text that quotes one; see `deny_match`.
DENY_PATTERNS = (
    "*:*assumptions*", "*:*definition*", "*:*.reading", "*:*not_captured*", "*:*approximation*",
    "pricing:spot", "pricing:levels_in_index_points*", "pricing:market_summary.forwards_at_observations*",
    "pricing:observation_schedule.rows[*].*_level_points",
    "calibration:spot", "calibration:spot_check_vs_sx5e_history*", "calibration:pillars[*].fwd", "calibration:fwd_by_year*",
    "calibration:atm_vol_check_per_expiry[*].market", "calibration:skew_90_110_check_nearest_expiry*.market",
    "validation:market.spot", "validation:*rows[*].settle*", "validation:*rows[*].open_interest", "validation:*rows[*].iv_eurex",
    "validation:*rows[*].strike", "validation:*expiries[*].F", "validation:*expiries[*].df", "validation:*failed_*[*].strike",
    "validation:eurex_repricing*.rows[*].iv_mc", "validation:eurex_repricing*.rows[*].iv_surface", "validation:eurex_repricing*.rows[*].mc",
    "validation:*failed_*[*].moneyness", "validation:*failed_*[*].expiry*",
    "backtest_historical_terms:*sigma*", "backtest_historical_terms:*proxy_vol*", "backtest_historical_terms:*spot*", "backtest_historical_terms:*vol_spikes*",
    "hedging:*.sigma",
    "inlife:*spot*", "market_history:rows[*].spot",
    "dividends:*points*", "dividends:*fexd*", "dividends:*forward*",
    "risk:market.*", "risk:*spot_after", "risk:*forward_5y*", "risk:scenarios.*.inputs.*",
    "risk:hedges_per_10m.delta.*", "risk:hedges_per_10m.dividend.*", "risk:hedges_per_10m.vega.strike",
    "risk:exposures_inception.dividend_by_year[*].dividend_points_per_10bp",
    "pde:spot", "pde:greeks.hedges_per_10m_pde.bank_delta_eur_per_index_point",
    "backtest:*dividend_coverage*", "backtest:*dividend_points*", "backtest:data.*",
    "benchmark:*", "client:*spot*", "client:breakeven*", "priips:history_window.*",
    "structuring:*spot*", "sensitivity:*spot*", "engine:*spot*",
)

# Two letters and ten alphanumerics (the ISIN layout, ISO 6166), and the LEI layout (ISO 17442: 18 alphanumerics and two
# check digits). Upper case only: an ordinary twelve-letter word is not an identifier.
ISIN_LIKE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}[A-Z0-9]{10}(?![A-Za-z0-9])")
LEI_LIKE = re.compile(r"(?<![A-Za-z0-9])[A-Z0-9]{18}[0-9]{2}(?![A-Za-z0-9])")
# Issuers of structured notes a reader could take the hypothetical issuer for (benchmark.json names some of them).
REAL_ISSUERS = re.compile(
    r"\b(?:BNP|Paribas|Soci[ée]t[ée] G[ée]n[ée]rale|Natixis|Cr[ée]dit Agricole|CIC|Barclays|BMO|CIBC|Deutsche Bank|BofA|Bank of America|"
    r"Goldman|Morgan Stanley|J\.?P\.? ?Morgan|UBS|HSBC|Citi(?:group|bank)?|Santander|UniCredit|Commerzbank|Nomura|Leonteq)\b"
)
# The same issuers written as a domain, an e-mail address or a URL slug would write them: in any case, spaces and dots removed,
# no word boundary ("societegenerale", "jpmorgan"). Only the names of five letters or more, and BNP: a shorter one (CIC, UBS,
# HSBC, Citi...) would match inside ordinary words.
ISSUERS_GLUED = re.compile(
    r"bnp|paribas|soci[ée]t[ée]g[ée]n[ée]rale|natixis|cr[ée]ditagricole|barclays|deutschebank|bankofamerica|goldman|"
    r"morganstanley|jpmorgan|citigroup|citibank|santander|unicredit|commerzbank|nomura|leonteq",
    re.IGNORECASE,
)
EMAIL_ADDRESS = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|mailto:", re.IGNORECASE)
BANNED_WORDS = re.compile(r"\b(?:live|weekly|schedule[ds]?|refresh(?:es)? themselves)\b", re.IGNORECASE)

# Definition expressions that hold a digit and may stand in the visible text without a metrics key: removed from the text
# before the search for numbers. An expression, never a bare number: "50" alone would let any 50 through.
ALLOWED_LITERALS: frozenset[str] = frozenset(
    {
        "Euro Stoxx 50",
        "EURO STOXX 50",
        "SX5E",
        "nearest 5 bp",  # rounding rule of the quoted coupon (pricing.json: coupon_quoted_rule, free text the page may not print)
        "100,000-path",  # timing benchmark of the surrogate: hard-coded in scripts/train_surrogate.py, named by surrogate:speed.mc_100k_*
        "2008-like",  # name of a crash scenario (risk:scenarios.crisis_2008_like)
        "float64",  # floating-point type of the reference Monte Carlo pricer (surrogate:speed.mc_dtype_note, free text)
        "float32",  # floating-point type of the network and of the same-precision Monte Carlo (surrogate:speed.nn_dtype)
    }
)

# Attributes whose value is a position or a size in a drawing, not a datum: coordinates come from allowlisted values, and
# their coincidences with a raw value would be false positives that change from one refresh to the next. Lower case, as the
# HTML parser lowers attribute names.
GEOMETRY_ATTRS = frozenset({"x", "y", "x1", "x2", "y1", "y2", "cx", "cy", "r", "rx", "ry", "width", "height", "d", "points", "viewbox", "transform", "stroke-width", "font-size", "offset"})
# Where a number can sit outside the text of the page: the attributes a reader sees (tooltips, labels, metadata) or a script reads.
UNTRACED_ATTRS = ("title", "alt", "aria-label", "content", "data-*")

NUMBER_TOKEN = re.compile(r"\d[\d,.]*\d|\d")
# A number as the page prints it: digits with thousands separators and decimals, not glued to another digit or separator.
NUMBER_RUN = re.compile(r"(?<![\d.,])\d+(?:[.,]\d+)*")
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?")

# Smallest number of significant digits of a raw value worth looking for, and of a printed form worth matching.
RAW_MIN_DIGITS = 4
VARIANT_MIN_DIGITS = 3
# Years a page may print: integers between these bounds are not index levels.
YEAR_MIN, YEAR_MAX = 1900, 2099
# Scales of a printed form of a value x: x itself (points), x as a percentage, x per thousand and per million.
VARIANT_SCALES = (1, 100, 0.01, 0.001)
INDEX_RE = re.compile(r"\[-?\d+\]")
LIST_WILDCARD = "[*]"
SENTINEL = "\x00"


# Raw third-party values
def deny_match(label: str, patterns: Sequence[str] = DENY_PATTERNS) -> str | None:
    """The first pattern of `patterns` that covers `label` (`<section>:<path>`), or None.

    List indexes of the label (`[3]`, `[-1]`) are read as `[*]`. fnmatch would read `[*]` as a character class, so `[*]` is
    replaced by a sentinel character in label and pattern before matching."""
    flat = INDEX_RE.sub(LIST_WILDCARD, label).replace(LIST_WILDCARD, SENTINEL)
    for pattern in patterns:
        if fnmatch.fnmatchcase(flat, pattern.replace(LIST_WILDCARD, SENTINEL)):
            return pattern
    return None


def _significant_digits(x: float) -> int:
    """Digits of |x| written in plain decimal notation, leading zeros dropped: 6700 -> 4, 5123.47 -> 6, 0.067 -> 2."""
    x = abs(x)
    if x.is_integer():
        return len(str(int(x)))
    return len(Decimal(repr(x)).as_tuple().digits)


def _printed_digits(text: str) -> int:
    """Significant digits of a printed number: separators and leading zeros dropped, trailing zeros kept only after a decimal
    point ("6.70" -> 3, "5,123" -> 4, "2000" -> 1, "6,700" -> 2). Zeros closing a form without a decimal point are scale:
    counting them would make `width:100%` or `font-weight:800` in the markup match a raw value."""
    compact = text.replace(",", "")
    if "." not in compact:
        compact = compact.rstrip("0")
    return len(compact.replace(".", "").lstrip("0"))


def _join(path: str, part: str) -> str:
    """`path` followed by a key (`a.b`) or by an index or a quoted key (`a[0]`, `a["b.c"]`), as render_docs joins them."""
    return path + part if part.startswith("[") or not path else f"{path}.{part}"


def _leaves(section: str, node: object, path: str = "") -> Iterator[tuple[str, object]]:
    """Every leaf of `node` with its label `<section>:<path>`, in document order; the label is written as render_docs writes it."""
    if isinstance(node, dict):
        for key, child in node.items():
            yield from _leaves(section, child, _join(path, Step("key", key=key).label()))
    elif isinstance(node, list):
        for i, child in enumerate(node):
            yield from _leaves(section, child, _join(path, Step("index", index=i).label()))
    else:
        yield f"{section}:{path}", node


def _numbers_in(leaf: object) -> list[float]:
    """The numbers a leaf holds: itself if numeric, those written in it if a string; never a year, an ISO date or a boolean."""
    if isinstance(leaf, bool):
        return []
    if isinstance(leaf, int):
        return [] if YEAR_MIN <= leaf <= YEAR_MAX else [float(leaf)]
    if isinstance(leaf, float):
        return [leaf] if math.isfinite(leaf) else []
    if not isinstance(leaf, str):
        return []
    found = []
    for token in NUMBER_TOKEN.findall(ISO_DATE.sub(" ", leaf)):
        if token.isdigit() and YEAR_MIN <= int(token) <= YEAR_MAX:
            continue
        try:
            found.append(float(token.replace(",", "")))
        except ValueError:  # "1.2.3": a version or a list, not a quantity
            continue
    return found


def raw_values(metrics_dir: Path) -> dict[float, str]:
    """The numeric leaves, and numbers written in strings, whose label `deny_match` covers.

    Only values of at least four significant digits are kept; years (1900 to 2099) and ISO dates are not raw values. Each value
    maps to the label of its first occurrence, files in name order, then document order."""
    raw: dict[float, str] = {}
    for path in sorted(Path(metrics_dir).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for label, leaf in _leaves(path.stem, data):
            if deny_match(label) is None:
                continue
            for x in _numbers_in(leaf):
                if _significant_digits(x) >= RAW_MIN_DIGITS:
                    raw.setdefault(x, label)
    return raw


def value_variants(x: float) -> set[str]:
    """The forms in which a page could print the magnitude of `x`: x times 1, 100, 0.01 and 0.001, rounded to 0, 1 or 2
    decimals, with and without a thousands separator, keeping those of at least three significant digits."""
    out = set()
    for scale in VARIANT_SCALES:
        y = abs(x) * scale
        for decimals in range(3):
            for form in (f"{y:.{decimals}f}", f"{y:,.{decimals}f}"):
                if _printed_digits(form) >= VARIANT_MIN_DIGITS:
                    out.add(form)
    return out


def find_raw_leaks(text: str, raw: Mapping[float, str]) -> list[str]:
    """The raw values of `raw` that `text` prints, as "<token> (<label>)" in order of appearance, each token once per label.

    A form counts only as a whole token. Run it on `scannable_text(..., include_code=True)` and not on marked text: a traced
    value may coincide with a form of a raw one (a strike of 6,700 prints as 6.70, like a coupon)."""
    labels_of: dict[str, list[str]] = {}
    for x, label in raw.items():
        for form in value_variants(x):
            labels = labels_of.setdefault(form, [])
            if label not in labels:
                labels.append(label)
    leaks: list[str] = []
    for token in NUMBER_RUN.findall(text):
        for label in labels_of.get(token, ()):
            leak = f"{token} ({label})"
            if leak not in leaks:
                leaks.append(leak)
    return leaks


# Scannable text
CODE_TAGS = frozenset({"script", "style"})


class _TextCollector(HTMLParser):
    """Collects text nodes and attribute values, one per entry, in document order."""

    def __init__(self, include_code: bool, attrs: Collection[str] | None):
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self._include_code = include_code
        self._geometry_out = attrs is None
        names = [a.lower() for a in attrs or ()]
        self._names = frozenset(n for n in names if not n.endswith("*"))
        self._prefixes = tuple(n[:-1] for n in names if n.endswith("*"))
        self._in_code = False
        self._buffer: list[str] = []

    def _flush(self) -> None:
        text = "".join(self._buffer).strip()
        self._buffer.clear()
        if text:
            self.lines.append(text)

    def _wants(self, name: str) -> bool:
        name = name.lower()
        if self._geometry_out:
            return name not in GEOMETRY_ATTRS
        return name in self._names or name.startswith(self._prefixes)

    def handle_data(self, data: str) -> None:
        if self._include_code or not self._in_code:
            self._buffer.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._flush()
        if tag in CODE_TAGS:
            self._in_code = True
        if tag == "meta" and any(n.lower() == "name" and (v or "").strip().lower() == "viewport" for n, v in attrs):
            return  # the viewport declaration is layout, never a datum
        for name, value in attrs:
            if value is not None and value.strip() and self._wants(name):
                self.lines.append(value.strip())

    def handle_endtag(self, tag: str) -> None:
        self._flush()
        if tag in CODE_TAGS:
            self._in_code = False

    def close(self) -> None:
        super().close()
        self._flush()


def scannable_text(html: str, *, include_code: bool, attrs: Collection[str] | None = None) -> str:
    """The text nodes and the attribute values of `html`, one per line, without the marked segments.

    `attrs=None` reads every attribute but the geometry of a drawing; otherwise only the names given, `"data-*"` standing for a
    prefix. `<script>` and `<style>` are read only with `include_code`, `<meta name="viewport">` not at all."""
    parser = _TextCollector(include_code, attrs)
    parser.feed(MARKED.sub("", html))
    parser.close()
    return "\n".join(parser.lines)


# Forbidden content and traceability
# Class of finding and the text that triggers it; the first match of each distinct text is reported.
FORBIDDEN_CLASSES = (
    ("HTML comment", re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)),
    ("machine path", re.compile(r"/(?:Users|private)/[^\s\"'<>]*")),
    ("workflow id", re.compile(r"\bwf_[0-9a-f][\w-]*")),
    ("UUID", re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)),
    ("issuer or bank name", REAL_ISSUERS),
    ("issuer or bank name (glued or lower case)", ISSUERS_GLUED),
    ("e-mail address", EMAIL_ADDRESS),
    ("ISIN-like identifier", ISIN_LIKE),
    ("LEI-like identifier", LEI_LIKE),
    ("personal name outside the signature", re.compile(r"\bJules\b(?! Ventre\b)")),
    ("banned word", BANNED_WORDS),
    ("key name", re.compile(r"\b[a-z0-9]+(?:_[a-z0-9]+)+\b")),
)
# An attribute that makes the browser fetch or send to a URL, and its value (double-quoted, single-quoted or bare); a URL there
# is external when it starts with http(s):// or // (protocol-relative), `\` standing for `/` and tabs and line breaks dropped,
# as a browser reads it. srcset and imagesrcset hold a list of "<url> <descriptor>" candidates, ping a list of URLs separated by
# blanks: each of their URLs is checked.
EXTERNAL_URL = re.compile(
    r"""\b(src|href|srcset|imagesrcset|data|poster|action|formaction|ping)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))""", re.IGNORECASE
)
EXTERNAL_START = re.compile(r"(?:https?:)?[\\/]{2}", re.IGNORECASE)
# A <meta http-equiv="refresh"> tag (its value written bare, quoted, padded, or as character references): it redirects the page,
# to another origin or not. The page never moves on its own.
META_TAG = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)
META_REFRESH = re.compile(r"""\bhttp-equiv\s*=\s*(?:"\s*refresh\s*"|'\s*refresh\s*'|refresh(?![\w-]))""", re.IGNORECASE)
EXCERPT = 60


def _excerpt(text: str) -> str:
    return text if len(text) <= EXCERPT else text[:EXCERPT] + "..."


def _attribute_urls(name: str, value: str) -> list[str]:
    """The URLs of an attribute value, entities decoded and surrounding spaces removed: each candidate of a srcset, else the value."""
    value, name = unescape(value), name.lower()
    if name == "ping":
        return value.split()
    if name not in ("srcset", "imagesrcset"):
        return [value.strip()]
    return [candidate.split()[0] for candidate in value.split(",") if candidate.strip()]


def find_forbidden(text: str, *, allowed_urls: Collection[str] = ()) -> list[str]:
    """What a published file may not hold, as "<class>: <text>": see FORBIDDEN_CLASSES, a `<meta http-equiv="refresh">` tag, and
    a URL to http(s):// or // in an attribute of EXTERNAL_URL that is not exactly one of `allowed_urls`. The classes read
    attribute values too: an allowed URL is exempt from the external-resource check only."""
    allowed = set(allowed_urls)
    found: list[str] = []
    for kind, pattern in FORBIDDEN_CLASSES:
        for m in pattern.finditer(text):
            finding = f"{kind}: {_excerpt(m.group(0))}"
            if finding not in found:
                found.append(finding)
    for m in META_TAG.finditer(text):
        finding = f"meta refresh: {_excerpt(m.group(0))}"
        if META_REFRESH.search(unescape(m.group(0))) and finding not in found:
            found.append(finding)
    for m in EXTERNAL_URL.finditer(text):
        value = next(v for v in m.group(2, 3, 4) if v is not None)
        for url in _attribute_urls(m.group(1), value):
            finding = f"external resource: {_excerpt(url)}"
            if EXTERNAL_START.match(re.sub(r"[\t\n\r]", "", url)) and url not in allowed and finding not in found:
                found.append(finding)
    return found


JS_TOKEN = re.compile(
    r"""(?P<string>"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'|`(?:[^`\\]|\\.)*`)"""
    r"""|(?P<comment>//[^\n]*|/\*.*?(?:\*/|\Z))"""
    r"""|(?P<number>(?<![\w$.])(?:0[xX][0-9a-fA-F]+|\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?![\w$]))""",
    re.DOTALL,
)
JS_ALLOWED_NUMBERS = frozenset({"0", "1"})
# A JS escape sequence: \u{H..}, \uHHHH, \xHH, or a backslash and one character (a line continuation, \r\n included, is removed).
JS_ESCAPE = re.compile(r"\\(?:u\{([0-9a-fA-F]+)\}|u([0-9a-fA-F]{4})|x([0-9a-fA-F]{2})|(\r\n|[\s\S]))")
JS_SIMPLE_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f", "v": "\v", "0": "\0", "\n": "", "\r": "", "\r\n": "", "\u2028": "", "\u2029": ""}
# An address a browser fetches from another origin, in the value of a string, `\` standing for `/`: http(s):// anywhere in it
# (a markup string such as `<img src="https://...">` included), or // (protocol-relative) at the start of the string, blanks
# before it allowed (a fragment such as "//" counts: "https:" + "//" + host), or right after a quote, `=`, `(` or a blank and
# followed by a host character (`src=//host`, `url(//host)`). "a//b" and "/assets/x" are not addresses.
JS_EXTERNAL_URL = re.compile(r"https?:[\\/]{2}|\A\s*[\\/]{2}|(?<=[\s\"'=(])[\\/]{2}[\w$\[]", re.IGNORECASE)


def _js_unescape(content: str) -> str:
    """The value of the content of a JS string or template literal: `\\x68`, `\\u0068`, `\\u{68}` and `\\/` read as the character they stand for."""

    def decode(m: re.Match[str]) -> str:
        code = m.group(1) or m.group(2) or m.group(3)
        if code is None:
            return JS_SIMPLE_ESCAPES.get(m.group(4), m.group(4))
        return chr(int(code, 16)) if int(code, 16) <= 0x10FFFF else m.group(0)

    return JS_ESCAPE.sub(decode, content)


def find_js_problems(js: str, allowed: Collection[str] = ALLOWED_LITERALS) -> list[str]:
    """The comments (`//`, `/* */`), the numeric literals other than 0 and 1, every number typed inside a string or a template
    literal, and every string that holds an address of JS_EXTERNAL_URL, as "<class>: <text>". A string is one token, so a `//`
    in it is not a comment; its content is searched once the expressions of `allowed` are removed, and for the URL check with
    its escapes decoded. The script prints only numbers the page has already formatted and traced."""
    found = []
    for m in JS_TOKEN.finditer(js):
        if m.lastgroup == "comment":
            found.append(f"script comment: {_excerpt(m.group(0))}")
        elif m.lastgroup == "number" and m.group(0) not in JS_ALLOWED_NUMBERS:
            found.append(f"script numeric literal: {m.group(0)}")
        elif m.lastgroup == "string":
            content = m.group(0)[1:-1]
            value = _js_unescape(content)
            if JS_EXTERNAL_URL.search(value):
                found.append(f"external URL in a JS string: {_excerpt(m.group(0))}")
            for literal in sorted(allowed, key=len, reverse=True):
                content = content.replace(literal, " ")
            found += [f"number typed in a JS string: {token} in {_excerpt(m.group(0))}" for token in NUMBER_TOKEN.findall(content)]
    return found


class _ScriptCollector(HTMLParser):
    """Collects the `<script>` elements of a page: their attributes and the text of their body, in document order."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.scripts: list[tuple[dict[str, str | None], list[str]]] = []
        self._open = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "script":
            self.scripts.append((dict(attrs), []))
            self._open = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._open = False

    def handle_data(self, data: str) -> None:
        if self._open:
            self.scripts[-1][1].append(data)


def script_elements(html: str) -> list[tuple[dict[str, str | None], str]]:
    """Every `<script>` element of `html` as (attributes with lower-case names, text of the body), in document order."""
    parser = _ScriptCollector()
    parser.feed(html)
    parser.close()
    return [(attrs, "".join(parts)) for attrs, parts in parser.scripts]


def find_script_problems(html: str, *, checked: Collection[str] = ()) -> list[str]:
    """What the `<script>` elements of a page may not be or hold: a `src` attribute (the only script allowed is inline), and, in
    each body, what `find_js_problems` reports, as "in a <script> element: <problem>".

    A body equal to one of `checked` (blanks around it ignored) has already been checked and is skipped."""
    known = {text.strip() for text in checked}
    found = []
    for attrs, body in script_elements(html):
        if "src" in attrs:
            found.append(f"script with a src attribute: {_excerpt(attrs['src'] or '')}")
        if body.strip() not in known:
            found += [f"in a <script> element: {p}" for p in find_js_problems(body)]
    return found


def untraced_numbers(html: str, allowed: Collection[str] = ALLOWED_LITERALS) -> list[str]:
    """The numbers of `html` that no metrics key accounts for, in order of appearance.

    Read in the text nodes and in the attributes of UNTRACED_ATTRS, once the marked segments and the expressions of `allowed`
    are removed; `<script>` is left to `find_js_problems`."""
    text = scannable_text(html, include_code=False, attrs=UNTRACED_ATTRS)
    for literal in sorted(allowed, key=len, reverse=True):
        text = text.replace(literal, " ")
    return NUMBER_TOKEN.findall(text)


def find_code_comments(text: str) -> list[str]:
    """The comments (`/* ... */`, `<!-- ... -->`) of a published stylesheet or SVG file, an unterminated one included."""
    return re.findall(r"/\*.*?(?:\*/|\Z)|<!--.*?(?:-->|\Z)", text, re.DOTALL)
