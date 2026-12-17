"""Render docs/templates/*.tmpl into their targets, with every number read from results/metrics.

Usage:
  uv run python scripts/render_docs.py            # render every template, write the targets that changed
  uv run python scripts/render_docs.py --check    # render in memory; exit 1 if a target differs from disk
  options: --root DIR (repository root, default this repository), --metrics-dir DIR (default
           autocall.results.METRICS, which follows AUTOCALL_RESULTS_DIR, for this repository; else
           <root>/results/metrics)

Exit codes: 0 rendered (or up to date with --check); 1 --check found a target that differs from its
rendering or is missing; 2 a template could not be rendered (nothing is written in that case).

Library keywords of render_template (the command line uses neither): `target_suffix=".html"` accepts a target of that
suffix instead of .md; `mark=fn` replaces the output of every placeholder (never a condition operand) by `fn(text, label)`,
`label` being the metrics path it was read from, `<section>:<path>`, a loop variable standing for the element it is bound to.

Template format (UTF-8 text, one file per target, docs/templates/<name>.tmpl):
  - First line `<!-- target: <path> -->`: the output file, relative to the repository root (a
    Markdown file outside results/, data/ and docs/templates/). The line is replaced by a banner
    saying the file is generated.
  - Placeholder `{{<ref>}}` (on one line), <ref> = `<section>:<path>[|<formatter>]`: the value at <path> in
    results/metrics/<section>.json, formatted. <path> is a dot-separated list of keys with
    `[i]` for a list index (negative counts from the end), `["key.with.dots"]` for a key that holds
    dots or brackets, and `[field="value"]` for the unique list element whose `field` equals value
    (a string field compares as text, any other as its JSON text: `[value=0.5]`, `[memory=true]`).
    Inside a for block the variable of the loop takes the place of <section>: `{{row:kind|text}}` reads
    a key of the current element, `{{t|num:0}}` formats the element itself.
  - Assertion line `<!-- assert <ref> == <expected> -->`: the whole line is dropped from the output; the
    rendering fails unless the value equals <expected> (with a formatter: the formatted text; without: the
    JSON literal, e.g. `true`, `1.0`, `"V6I8"`). Assertions are for what holds by construction (the product
    spec, a unit, a definition), not for a result: wording that depends on a result goes in a conditional block.
  - Conditional block `{% if <cond> %} ... {% elif <cond> %} ... {% else %} ... {% endif %}` (elif and else
    optional): the first branch whose condition holds is rendered; the keys of the other branches need not
    exist, which is how a branch quotes numbers that only exist in its case.
  - Loop `{% for <var> in <ref> [if <cond>] [sep "<text>"] [last "<text>"] %} ... {% else %} ... {% endfor %}`
    (else optional): the body once per element of the list at <ref> (per entry of an object, bound as
    {"key": <name>, "value": <value>}) for which the filter <cond> holds, the renderings joined by sep ("" by
    default) and by last between the last two (sep by default); the else part when no element is selected (the
    variable is not bound there; without an else, selecting no element is an error). sep and last are JSON strings
    ("\u00a0" is a no-break space). <var> is a lower-case name that is neither a keyword nor a metrics section nor the
    variable of an enclosing loop.
  - Tags `{% ... %}` fit on one line and may sit inside a line of text, blocks may span lines and nest; a line
    holding nothing but tags and blanks is dropped whole, newline included, so a block can be laid out one tag
    per line.
  - Any other text, HTML comments included, is copied as is.

Conditions: `<operand> [<op> <operand>]` terms combined with `not`, `and`, `or` (binding in that order, no
parentheses; `and` and `or` stop at the first term that decides, so `x.compared and x.agree` never reads `agree`
when `compared` is false). An operand is a <ref> (a loop variable included) or a JSON literal: true, false, null, a
number, a "string". With a formatter a <ref> operand is its formatted text (`|sign` gives "+", "-" or "0",
`|date:year` "2007", `|num:1` the printed figure), except `|len`, which gives the count as a number.
  - no operator: the operand must be a JSON boolean (no truthiness: compare a number or a string explicitly);
  - `==`, `!=` (spaces around every operator): two operands of one kind (boolean, number, string), or a null on
    either side; a boolean never equals a number;
  - `<`, `<=`, `>`, `>=`: two numbers, or two ISO dates (YYYY-MM-DD).
A list or an object as an operand (compare its |len), two kinds mixed, or a missing key is an error.

Formatters (decimals d from 0 to 6; a leading "+" in the argument prints the sign of positive
values, e.g. `num:+1`; a trailing `:fr` uses a decimal comma and no-break spaces, e.g. `pct:1:fr`):
  pct:d     fraction as a percentage with the % sign:      0.06715 -> 6.72%
  bp:d      fraction in basis points (x 1e4), bare number: 7.19e-05 -> 0.7
  vp:d      volatility in vol points (x 100), bare number:  0.01 -> 1
  num:d     plain number with thousands separators:        96.2287 -> 96.2
  int       integer with thousands separators:             4375205.1 -> 4,375,205   (int:+ signs it)
  ms:d, us:d  seconds in milliseconds / microseconds, bare number
  date      ISO date checked and printed as is (date:long -> 23 October 2026, date:long:fr -> 23 octobre 2026 and
            1er octobre 2026, date:year -> 2026)
  len       number of elements of a list or an object
  sign      "+", "-" or "0" (in a condition, to word a direction: long/short, high/low)
  text      a string printed verbatim
  (none)    a string verbatim or an integer without separators (seeds, counts); anything else is an error
Units other than % are written in the template, next to the placeholder.

Errors (each names the template file and line; every error is reported, then exit 2): a missing metrics file or key,
an index out of range, a selector matching zero or several elements, a non-numeric or non-finite value under a numeric
formatter, an unknown formatter or tag, an unclosed placeholder or tag, a failed or malformed assertion (any
`<!-- assert` that is not a whole assertion line), an elif, else, endif or endfor without its block, a block left open
(named at the line of its opening tag), a malformed condition or for header, a condition operand of the wrong kind, a
for block that selects no element and has no else. A syntax error is reported wherever it stands; a key is only looked
up when its branch is rendered. Nothing is rendered as a blank or a fallback value.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import sys
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES_SUBDIR = Path("docs") / "templates"
TEMPLATE_SUFFIX = ".tmpl"
TARGET_SUFFIX = ".md"
# Targets may never land here: metrics and processed data are written by scripts only, templates by hand.
FORBIDDEN_TARGET_PREFIXES = (Path("results"), Path("data"), TEMPLATES_SUBDIR)

HEADER_RE = re.compile(r"^<!--\s*target:\s*(?P<target>\S+)\s*-->\s*$")
ASSERT_RE = re.compile(r"^\s*<!--\s*assert\s+(?P<body>.+?)\s+==\s+(?P<expected>.+?)\s*-->\s*$")
# Any other text that opens an assertion is a malformed one and is reported, since copied as a comment it would skip the check.
ASSERT_START_RE = re.compile(r"<!--\s*assert\b")
PLACEHOLDER_RE = re.compile(r"\{\{(?P<body>.*?)\}\}")
# A placeholder or a tag, in the order they stand on a line.
TOKEN_RE = re.compile(r"\{\{(?P<ph>.*?)\}\}|\{%(?P<tag>.*?)%\}")
TAG_RE = re.compile(r"\{%(?P<body>.*?)%\}")
SECTION_RE = re.compile(r"^(?P<section>[a-z0-9_]+):(?P<rest>.+)$", re.DOTALL)
NAME_RE = re.compile(r"[^.\[\]|\s]+")
FIELD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
INDEX_RE = re.compile(r"-?\d+")
FORMAT_RE = re.compile(r"^(?P<name>[a-z]+)(?::(?P<arg>[^:\s]*))?(?::(?P<locale>[a-z]+))?$")
BARE_REF_RE = re.compile(r"^(?P<name>[a-z_][a-z0-9_]*)(?P<rest>\|.*)?$", re.DOTALL)
VAR_RE = re.compile(r"[a-z_][a-z0-9_]*")
COMPARISON_OPS = ("==", "!=", "<", "<=", ">", ">=")
CONDITION_KEYWORDS = frozenset({"and", "or", "not"})
JSON_WORDS = frozenset({"true", "false", "null"})
# Words a loop variable may not take: they mean something in a tag or a condition.
RESERVED_WORDS = CONDITION_KEYWORDS | JSON_WORDS | {"in", "if", "sep", "last", "for", "else", "elif", "endif", "endfor"}
NBSP = "\u00a0"
MAX_DECIMALS = 6


class RenderError(Exception):
    """A template could not be rendered; `problems` lists every error with its file and line."""

    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__("\n".join(self.problems))


class ValueProblem(Exception):
    """A placeholder could not be resolved or formatted (message without location)."""


@dataclass(frozen=True)
class Step:
    kind: str
    key: str = ""
    index: int = 0
    value: str = ""

    def label(self) -> str:
        if self.kind == "key":
            return self.key if NAME_RE.fullmatch(self.key) else f'["{self.key}"]'
        if self.kind == "index":
            return f"[{self.index}]"
        return f'[{self.key}="{self.value}"]'


@dataclass(frozen=True)
class Placeholder:
    section: str
    steps: tuple[Step, ...]
    formatter: str | None
    arg: str | None
    locale: str | None
    source: str

    def path_label(self) -> str:
        out = ""
        for s in self.steps:
            out = _join(out, s)
        return out


def _join(done: str, step: Step) -> str:
    lab = step.label()
    return lab if not done else (done + lab if lab.startswith("[") else f"{done}.{lab}")


def _read_quoted(text: str, i: int) -> tuple[str, int]:
    quote = text[i]
    end = text.find(quote, i + 1)
    if end < 0:
        raise ValueProblem(f"unclosed quote in {text!r}")
    return text[i + 1 : end], end + 1


def parse_path(text: str) -> tuple[tuple[Step, ...], str]:
    """Parse a key path from the start of `text`; returns the steps and the unparsed rest (from `|`)."""
    steps: list[Step] = []
    i, n = 0, len(text)
    while i < n and text[i] != "|":
        c = text[i]
        if c == "." and steps:
            m = NAME_RE.match(text, i + 1)
            if not m:
                raise ValueProblem(f"empty key after '.' at position {i} of {text!r}")
            steps.append(Step("key", key=m.group()))
            i = m.end()
        elif c == "[":
            i += 1
            if i < n and text[i] in "\"'":
                key, i = _read_quoted(text, i)
                steps.append(Step("key", key=key))
            elif (m := INDEX_RE.match(text, i)) and m.end() < n and text[m.end()] == "]":
                steps.append(Step("index", index=int(m.group())))
                i = m.end()
            elif (m := FIELD_RE.match(text, i)) and m.end() < n and text[m.end()] == "=":
                field_name, i = m.group(), m.end() + 1
                if i < n and text[i] in "\"'":
                    value, i = _read_quoted(text, i)
                else:
                    end = text.find("]", i)
                    if end < 0:
                        raise ValueProblem(f"unclosed '[' in {text!r}")
                    value, i = text[i:end].strip(), end
                steps.append(Step("select", key=field_name, value=value))
            else:
                raise ValueProblem(f'bad bracket at position {i - 1} of {text!r}: expected [int], ["key"] or [field=value]')
            if i >= n or text[i] != "]":
                raise ValueProblem(f"unclosed '[' in {text!r}")
            i += 1
        elif not steps and (m := NAME_RE.match(text, i)):
            steps.append(Step("key", key=m.group()))
            i = m.end()
        else:
            raise ValueProblem(f"unexpected {c!r} at position {i} of {text!r}")
    if not steps:
        raise ValueProblem(f"empty key path in {text!r}")
    return tuple(steps), text[i:]


def _parse_formatter(rest: str, source: str) -> tuple[str | None, str | None, str | None]:
    """`|name[:arg][:locale]` (or "") -> (formatter, arg, locale)."""
    if not rest:
        return None, None, None
    spec = rest[1:].strip()
    fm = FORMAT_RE.match(spec)
    if not fm:
        raise ValueProblem(f"bad formatter {spec!r} in {source!r}")
    formatter, arg, locale = fm.group("name"), fm.group("arg"), fm.group("locale")
    if formatter not in FORMATTERS:
        raise ValueProblem(f"unknown formatter {formatter!r} in {source!r} (known: {', '.join(sorted(FORMATTERS))})")
    if locale not in (None, "fr"):
        raise ValueProblem(f"unknown locale {locale!r} in {source!r} (known: fr)")
    return formatter, arg, locale


def parse_placeholder(body: str, loop_vars: Collection[str] = ()) -> Placeholder:
    """`section:path|formatter[:arg][:locale]` -> Placeholder; `var|formatter` too when `var` is in `loop_vars`."""
    source = body.strip()
    m = SECTION_RE.match(source)
    if m:
        steps, rest = parse_path(m.group("rest"))
        return Placeholder(m.group("section"), steps, *_parse_formatter(rest, source), source)
    bare = BARE_REF_RE.match(source)
    if bare and bare.group("name") in loop_vars:
        return Placeholder(bare.group("name"), (), *_parse_formatter(bare.group("rest") or "", source), source)
    raise ValueProblem(
        f"{source!r} is not <section>:<path>[|<formatter>] (section: lower-case metrics file name, or the variable of an enclosing for)"
    )


def _selector_text(v: object) -> str:
    return v if isinstance(v, str) else json.dumps(v)


def resolve(doc: object, steps: Sequence[Step]) -> object:
    """Walk `steps` into the parsed JSON `doc`; raises ValueProblem naming the first step that fails."""
    cur, done = doc, ""
    for s in steps:
        here = _join(done, s)
        if s.kind == "key":
            if not isinstance(cur, dict):
                raise ValueProblem(f"{done or '<root>'} is a {type(cur).__name__}, not an object: cannot read key {s.key!r}")
            if s.key not in cur:
                keys = ", ".join(sorted(cur)[:12]) + (", ..." if len(cur) > 12 else "")
                raise ValueProblem(f"key {s.key!r} not found under {done or '<root>'} (keys: {keys})")
            cur = cur[s.key]
        elif s.kind == "index":
            if not isinstance(cur, list):
                raise ValueProblem(f"{done or '<root>'} is a {type(cur).__name__}, not a list: cannot take [{s.index}]")
            if not -len(cur) <= s.index < len(cur):
                raise ValueProblem(f"index [{s.index}] out of range under {done or '<root>'} (length {len(cur)})")
            cur = cur[s.index]
        else:
            if not isinstance(cur, list):
                raise ValueProblem(f"{done or '<root>'} is a {type(cur).__name__}, not a list: cannot select {s.label()}")
            hits = [x for x in cur if isinstance(x, dict) and s.key in x and _selector_text(x[s.key]) == s.value]
            if len(hits) != 1:
                raise ValueProblem(f"selector {s.label()} matches {len(hits)} elements under {done or '<root>'} (exactly 1 required)")
            cur = hits[0]
        done = here
    return cur


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueProblem(f"value {json.dumps(value)[:80]} is not a number")
    x = float(value)
    if not math.isfinite(x):
        raise ValueProblem(f"value {value!r} is not finite")
    return x


def _decimals(arg: str | None) -> tuple[int, bool]:
    """Parse a formatter argument "[+]d" -> (decimals, signed)."""
    signed = bool(arg) and arg.startswith("+")
    digits = arg[1:] if signed else (arg or "")
    if not digits:
        raise ValueProblem("this formatter needs a number of decimals, e.g. pct:2 or pct:+1")
    if not digits.isdigit() or int(digits) > MAX_DECIMALS:
        raise ValueProblem(f"decimals must be an integer from 0 to {MAX_DECIMALS}, got {arg!r}")
    return int(digits), signed


def _fixed(x: float, decimals: int, signed: bool, locale: str | None) -> str:
    """Fixed-point text with thousands separators; a value that rounds to zero prints without sign."""
    if float(f"{x:.{decimals}f}") == 0.0:
        x = 0.0
    text = f"{x:,.{decimals}f}"
    if signed and x > 0:
        text = "+" + text
    if locale == "fr":
        text = text.replace(",", "\x00").replace(".", ",").replace("\x00", NBSP)
    return text


def _scaled(scale: float, percent: bool = False):
    """Formatter of value * scale with the decimals of its argument; `percent` appends the % sign."""

    def fmt(value: object, arg: str | None, locale: str | None) -> str:
        decimals, signed = _decimals(arg)
        text = _fixed(_number(value) * scale, decimals, signed, locale)
        if percent:
            text += NBSP + "%" if locale == "fr" else "%"
        return text

    return fmt


def _fmt_int(value: object, arg: str | None, locale: str | None) -> str:
    if arg not in (None, "", "+"):
        raise ValueProblem(f"int takes no decimals (int or int:+), got {arg!r}")
    return _fixed(_number(value), 0, arg == "+", locale)


def _as_date(value: object) -> date:
    if not isinstance(value, str):
        raise ValueProblem(f"value {json.dumps(value)[:80]} is not an ISO date string")
    try:
        return date.fromisoformat(value) if len(value) == 10 else datetime.fromisoformat(value).date()
    except ValueError as e:
        raise ValueProblem(f"value {value!r} is not an ISO date") from e


MONTHS_EN = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
MONTHS_FR = ("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre")


def _fmt_date(value: object, arg: str | None, locale: str | None) -> str:
    d = _as_date(value)
    if arg in (None, ""):
        return d.isoformat()
    if arg == "year":
        return str(d.year)
    if arg == "long":
        if locale == "fr":  # French writes the first day of a month as an ordinal: 1er octobre 2026, 2 octobre 2026
            return f"{'1er' if d.day == 1 else d.day} {MONTHS_FR[d.month - 1]} {d.year}"
        return f"{d.day} {MONTHS_EN[d.month - 1]} {d.year}"
    raise ValueProblem(f"date takes no argument, :long or :year, got {arg!r}")


def _fmt_len(value: object, arg: str | None, locale: str | None) -> str:
    if arg not in (None, ""):
        raise ValueProblem(f"len takes no argument, got {arg!r}")
    if not isinstance(value, (list, dict)):
        raise ValueProblem(f"value {json.dumps(value)[:80]} is not a list or an object")
    return str(len(value))


def _fmt_sign(value: object, arg: str | None, locale: str | None) -> str:
    if arg not in (None, ""):
        raise ValueProblem(f"sign takes no argument, got {arg!r}")
    x = _number(value)
    return "+" if x > 0 else ("-" if x < 0 else "0")


def _fmt_text(value: object, arg: str | None, locale: str | None) -> str:
    if arg not in (None, ""):
        raise ValueProblem(f"text takes no argument, got {arg!r}")
    if not isinstance(value, str):
        raise ValueProblem(f"value {json.dumps(value)[:80]} is not a string")
    if not value.strip():
        raise ValueProblem("value is an empty string")
    return value


FORMATTERS = {
    "pct": _scaled(100.0, percent=True),
    "bp": _scaled(1e4),
    "vp": _scaled(100.0),
    "num": _scaled(1.0),
    "int": _fmt_int,
    "ms": _scaled(1e3),
    "us": _scaled(1e6),
    "date": _fmt_date,
    "len": _fmt_len,
    "sign": _fmt_sign,
    "text": _fmt_text,
}


def format_value(value: object, formatter: str | None, arg: str | None = None, locale: str | None = None) -> str:
    """Format a resolved metrics value; raises ValueProblem when the value does not fit the formatter."""
    if formatter is None:
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
        raise ValueProblem(f"value {json.dumps(value)[:80]} needs a formatter (pct, bp, vp, num, int, ms, us, date, len, sign, text)")
    if formatter not in FORMATTERS:
        raise ValueProblem(f"unknown formatter {formatter!r}")
    return FORMATTERS[formatter](value, arg, locale)


class Metrics:
    """Lazy, cached reader of results/metrics/<section>.json."""

    def __init__(self, metrics_dir: Path):
        self.dir = Path(metrics_dir)
        self._cache: dict[str, object] = {}

    def has_section(self, name: str) -> bool:
        return (self.dir / f"{name}.json").is_file()

    def section(self, name: str) -> object:
        if name not in self._cache:
            path = self.dir / f"{name}.json"
            if not path.is_file():
                raise ValueProblem(f"metrics file {path} not found")
            try:
                self._cache[name] = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as e:
                raise ValueProblem(f"metrics file {path} is not valid JSON: {e}") from e
        return self._cache[name]

    def value(self, ph: Placeholder) -> object:
        return resolve(self.section(ph.section), ph.steps)


class Scope:
    """The metrics plus the loop variables bound by the enclosing for blocks."""

    def __init__(self, metrics: Metrics, env: dict[str, object] | None = None):
        self.metrics = metrics
        self.env = env or {}

    def bind(self, name: str, value: object) -> Scope:
        return Scope(self.metrics, {**self.env, name: value})

    def value(self, ph: Placeholder) -> object:
        if ph.section in self.env:
            try:
                return resolve(self.env[ph.section], ph.steps)
            except ValueProblem as e:
                raise ValueProblem(f"loop variable {ph.section!r}: {e}") from e
        return self.metrics.value(ph)


class _Entry(dict):
    """The element a for over an object binds, {"key": <name>, "value": <value>}: marking tells it from a list element."""


@dataclass(frozen=True)
class Operand:
    """A reference to a metrics value (or to a loop variable), or a JSON literal."""

    ref: Placeholder | None = None
    literal: object = None

    def label(self) -> str:
        return self.ref.source if self.ref is not None else json.dumps(self.literal)


@dataclass(frozen=True)
class Comparison:
    """`left` alone (a boolean) or `left op right`."""

    left: Operand
    op: str | None = None
    right: Operand | None = None


@dataclass(frozen=True)
class BoolOp:
    """`not` (one item), `and` or `or` (two or more items)."""

    kind: str
    items: tuple


Condition = Comparison | BoolOp


def split_words(text: str) -> list[str]:
    """Split a tag on blanks outside quotes and brackets (`rows[id="a b"]` and `"a b"` stay whole)."""
    words: list[str] = []
    cur: list[str] = []
    depth, quote = 0, ""
    for ch in text:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = ""
            continue
        if ch in "\"'":
            quote = ch
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth < 0:
                raise ValueProblem(f"unbalanced ']' in {text.strip()!r}")
        elif ch.isspace() and depth == 0:
            if cur:
                words.append("".join(cur))
                cur = []
            continue
        cur.append(ch)
    if quote or depth:
        what = "quote" if quote else "'['"
        raise ValueProblem(f"unclosed {what} in {text.strip()!r}")
    if cur:
        words.append("".join(cur))
    return words


def _outside_brackets(word: str) -> str:
    """`word` without its quoted and bracketed parts."""
    return re.sub(r"\[[^\]]*\]|\"[^\"]*\"|'[^']*'", "", word)


def _parse_operand(words: Sequence[str], pos: int, loop_vars: Collection[str]) -> tuple[Operand, int]:
    if pos >= len(words):
        raise ValueProblem("the condition ends where an operand is expected")
    w = words[pos]
    if w in CONDITION_KEYWORDS or w in COMPARISON_OPS:
        raise ValueProblem(f"{w!r} where an operand is expected")
    if w in JSON_WORDS or w[0] in '"-0123456789':
        try:
            lit = json.loads(w)
        except json.JSONDecodeError as e:
            raise ValueProblem(f"bad literal {w!r} (a JSON true, false, null, number or \"string\")") from e
        if isinstance(lit, float) and not math.isfinite(lit):
            raise ValueProblem(f"bad literal {w!r} (not finite)")
        return Operand(literal=lit), pos + 1
    if re.search(r"[=<>!]", _outside_brackets(w)):
        raise ValueProblem(f"{w!r}: write spaces around a comparison operator")
    return Operand(ref=parse_placeholder(w, loop_vars)), pos + 1


def _parse_comparison(words: Sequence[str], pos: int, loop_vars: Collection[str]) -> tuple[Condition, int]:
    left, pos = _parse_operand(words, pos, loop_vars)
    if pos < len(words) and words[pos] in COMPARISON_OPS:
        op = words[pos]
        right, pos = _parse_operand(words, pos + 1, loop_vars)
        return Comparison(left, op, right), pos
    return Comparison(left), pos


def _parse_not(words: Sequence[str], pos: int, loop_vars: Collection[str]) -> tuple[Condition, int]:
    if pos < len(words) and words[pos] == "not":
        item, pos = _parse_not(words, pos + 1, loop_vars)
        return BoolOp("not", (item,)), pos
    return _parse_comparison(words, pos, loop_vars)


def _parse_chain(words: Sequence[str], pos: int, loop_vars: Collection[str], kind: str, inner) -> tuple[Condition, int]:
    items = []
    item, pos = inner(words, pos, loop_vars)
    items.append(item)
    while pos < len(words) and words[pos] == kind:
        item, pos = inner(words, pos + 1, loop_vars)
        items.append(item)
    return (items[0] if len(items) == 1 else BoolOp(kind, tuple(items))), pos


def _parse_and(words: Sequence[str], pos: int, loop_vars: Collection[str]) -> tuple[Condition, int]:
    return _parse_chain(words, pos, loop_vars, "and", _parse_not)


def parse_condition_words(words: Sequence[str], loop_vars: Collection[str] = ()) -> Condition:
    if not words:
        raise ValueProblem("empty condition")
    cond, pos = _parse_chain(words, 0, loop_vars, "or", _parse_and)
    if pos != len(words):
        raise ValueProblem(f"unexpected {words[pos]!r} in the condition {' '.join(words)!r} (an operator, and, or)")
    return cond


def parse_condition(text: str, loop_vars: Collection[str] = ()) -> Condition:
    """`a == 1 and not b.flag or c|len > 2` -> Condition; raises ValueProblem on a syntax error (no key is read)."""
    return parse_condition_words(split_words(text), loop_vars)


def _kind(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueProblem(f"value {value!r} is not finite")
        return "number"
    if isinstance(value, str):
        return "string"
    return "list" if isinstance(value, list) else "object"


def _is_iso_date(value: object) -> bool:
    if not (isinstance(value, str) and len(value) == 10):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _operand_value(o: Operand, scope: Scope) -> object:
    if o.ref is None:
        return o.literal
    value = scope.value(o.ref)
    if o.ref.formatter is None:
        if isinstance(value, (list, dict)):
            raise ValueProblem(f"{o.ref.source} is a{'' if isinstance(value, list) else 'n'} {_kind(value)}: compare its length (|len)")
        return value
    text = format_value(value, o.ref.formatter, o.ref.arg, o.ref.locale)
    return int(text) if o.ref.formatter == "len" else text


def _shown(o: Operand, value: object) -> str:
    return o.label() if o.ref is None else f"{o.ref.source} ({json.dumps(value)[:60]})"


def evaluate(cond: Condition, scope: Scope) -> bool:
    """Truth of `cond`; raises ValueProblem on a missing key or an operand of the wrong kind."""
    if isinstance(cond, BoolOp):
        if cond.kind == "not":
            return not evaluate(cond.items[0], scope)
        if cond.kind == "and":
            return all(evaluate(c, scope) for c in cond.items)
        return any(evaluate(c, scope) for c in cond.items)
    a = _operand_value(cond.left, scope)
    if cond.op is None:
        if not isinstance(a, bool):
            raise ValueProblem(f"condition {_shown(cond.left, a)} is not a boolean: compare it explicitly")
        return a
    b = _operand_value(cond.right, scope)
    ka, kb = _kind(a), _kind(b)
    if cond.op in ("==", "!="):
        if "null" in (ka, kb):
            equal = ka == kb
        elif ka != kb or ka in ("list", "object"):
            raise ValueProblem(f"cannot compare {_shown(cond.left, a)}, a {ka}, with {_shown(cond.right, b)}, a {kb}")
        else:
            equal = a == b
        return equal if cond.op == "==" else not equal
    if not ((ka == kb == "number") or (ka == kb == "string" and _is_iso_date(a) and _is_iso_date(b))):
        raise ValueProblem(f"{cond.op} needs two numbers or two ISO dates: {_shown(cond.left, a)} {cond.op} {_shown(cond.right, b)}")
    return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[cond.op]


def condition_refs(cond: Condition) -> list[Placeholder]:
    """The references a condition reads (loop variables included), in order."""
    if isinstance(cond, BoolOp):
        return [ph for c in cond.items for ph in condition_refs(c)]
    return [o.ref for o in (cond.left, cond.right) if o is not None and o.ref is not None]


@dataclass
class ValueNode:
    line: int
    source: str
    ph: Placeholder | None  # None: the placeholder did not parse (already reported)


@dataclass
class AssertNode:
    line: int
    ph: Placeholder
    expected: str


@dataclass
class Branch:
    line: int
    cond: Condition | None  # None: the else branch
    body: list = field(default_factory=list)


@dataclass
class IfNode:
    line: int
    branches: list[Branch]
    broken: bool = False  # a condition did not parse (already reported): nothing is rendered
    has_else: bool = False


@dataclass
class ForNode:
    line: int
    var: str
    ref: Placeholder | None
    cond: Condition | None
    sep: str
    last: str
    body: list = field(default_factory=list)
    else_body: list | None = None
    broken: bool = False


@dataclass
class ParsedTemplate:
    template: Path
    rel: str
    target: Path
    nodes: list
    problems: list[tuple[int, str]]
    structure_ok: bool  # every block is closed and every tag stands in its block


@dataclass(frozen=True)
class Rendered:
    template: Path
    target: Path  # relative to the repository root
    text: str


def _rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def banner(template_rel: str) -> str:
    return (
        f"<!-- Generated by scripts/render_docs.py from {template_rel} and results/metrics/*.json. "
        "Do not edit: edit the template, then run `uv run python scripts/render_docs.py`. -->\n"
    )


def _check_target(raw: str, suffix: str = TARGET_SUFFIX) -> Path:
    target = Path(raw)
    if target.is_absolute() or ".." in target.parts:
        raise ValueProblem(f"target {raw!r} must be a relative path inside the repository")
    if target.suffix != suffix:
        raise ValueProblem(f"target {raw!r} must be a {suffix} file")
    for prefix in FORBIDDEN_TARGET_PREFIXES:
        if target.parts[: len(prefix.parts)] == prefix.parts:
            raise ValueProblem(f"target {raw!r} lies under {prefix.as_posix()}/, which is never written by the renderer")
    return target


FOR_SYNTAX = 'for <var> in <section>:<path> [if <condition>] [sep "<text>"] [last "<text>"]'


def _json_string(words: Sequence[str], i: int, option: str) -> str:
    if i >= len(words):
        raise ValueProblem(f"{option} needs a JSON string, e.g. {option} \", \"")
    try:
        value = json.loads(words[i])
    except json.JSONDecodeError as e:
        raise ValueProblem(f"{option} {words[i]!r} is not a JSON string (double quotes)") from e
    if not isinstance(value, str):
        raise ValueProblem(f"{option} {words[i]!r} is not a JSON string (double quotes)")
    return value


def parse_for(text: str, loop_vars: Collection[str], has_section: Callable[[str], bool]) -> tuple[str, Placeholder, Condition | None, str, str]:
    """The header of a for tag (after `for`) -> (var, list reference, filter or None, sep, last)."""
    words = split_words(text)
    if len(words) < 3 or words[1] != "in":
        raise ValueProblem(f"expected '{FOR_SYNTAX}'")
    var = words[0]
    if not VAR_RE.fullmatch(var) or var in RESERVED_WORDS:
        raise ValueProblem(f"loop variable {var!r} must be a lower-case name and not a keyword")
    if var in loop_vars:
        raise ValueProblem(f"loop variable {var!r} is already bound by an enclosing for")
    if has_section(var):
        raise ValueProblem(f"loop variable {var!r} would hide results/metrics/{var}.json")
    ref = parse_placeholder(words[2], loop_vars)
    if ref.formatter is not None:
        raise ValueProblem(f"the list of a for takes no formatter: {words[2]!r}")
    i, cond, sep, last = 3, None, "", None
    if i < len(words) and words[i] == "if":
        j = i + 1
        while j < len(words) and words[j] not in ("sep", "last"):
            j += 1
        cond = parse_condition_words(words[i + 1 : j], [*loop_vars, var])
        i = j
    if i < len(words) and words[i] == "sep":
        sep, i = _json_string(words, i + 1, "sep"), i + 2
    if i < len(words) and words[i] == "last":
        last, i = _json_string(words, i + 1, "last"), i + 2
    if i != len(words):
        raise ValueProblem(f"unexpected {words[i]!r}: expected '{FOR_SYNTAX}'")
    return var, ref, cond, sep, sep if last is None else last


def _line_tokens(line: str) -> tuple[list[tuple[str, str]], bool, str | None]:
    """Split one line into ("text" | "ph" | "tag", content) tokens.

    Returns the tokens, whether the line holds nothing but tags and blanks (it is then dropped whole), and an
    unclosed-token problem or None.
    """
    tokens: list[tuple[str, str]] = []
    pos = 0
    for m in TOKEN_RE.finditer(line):
        if m.start() > pos:
            tokens.append(("text", line[pos : m.start()]))
        tokens.append(("ph", m.group("ph")) if m.group("ph") is not None else ("tag", m.group("tag")))
        pos = m.end()
    if pos < len(line):
        tokens.append(("text", line[pos:]))
    texts = "".join(t for kind, t in tokens if kind == "text")
    problem = None
    if "{{" in texts:
        problem = "unclosed placeholder '{{' (a placeholder must fit on one line)"
    elif "{%" in texts:
        problem = "unclosed tag '{%' (a tag must fit on one line)"
    tag_only = any(kind == "tag" for kind, _ in tokens) and all(kind == "tag" or not t.strip() for kind, t in tokens)
    return tokens, tag_only, problem


def parse_template(
    template: Path, root: Path, has_section: Callable[[str], bool] = lambda name: False, *, target_suffix: str = TARGET_SUFFIX
) -> ParsedTemplate:
    """Parse a template into a tree; syntax problems are collected with their line, header problems raise RenderError."""
    rel = _rel(template, root)
    lines = template.read_text(encoding="utf-8").splitlines(keepends=True)
    header = HEADER_RE.match(lines[0].rstrip("\n")) if lines else None
    if not header:
        raise RenderError([f"{rel}:1: first line must be '<!-- target: <path> -->'"])
    try:
        target = _check_target(header.group("target"), target_suffix)
    except ValueProblem as e:
        raise RenderError([f"{rel}:1: {e}"]) from e

    problems: list[tuple[int, str]] = []
    root_nodes: list = []
    stack: list[IfNode | ForNode] = []
    structure_ok = True

    def report(lineno: int, message: str) -> None:
        problems.append((lineno, f"{rel}:{lineno}: {message}"))

    def body() -> list:
        if not stack:
            return root_nodes
        top = stack[-1]
        if isinstance(top, IfNode):
            return top.branches[-1].body
        return top.else_body if top.else_body is not None else top.body

    def loop_vars() -> list[str]:
        return [f.var for f in stack if isinstance(f, ForNode) and f.else_body is None]

    def tag(content: str, lineno: int) -> None:
        nonlocal structure_ok
        words = content.strip().split(None, 1)
        if not words:
            report(lineno, "empty tag '{% %}'")
            return
        kw, rest = words[0], (words[1] if len(words) > 1 else "")
        top = stack[-1] if stack else None
        if kw in ("if", "elif"):
            try:
                cond = parse_condition(rest, loop_vars())
            except ValueProblem as e:
                report(lineno, f"{{% {kw} %}}: {e}")
                cond = None
            if kw == "if":
                node = IfNode(lineno, [Branch(lineno, cond)], broken=cond is None)
                body().append(node)
                stack.append(node)
            elif isinstance(top, IfNode) and not top.has_else:
                top.branches.append(Branch(lineno, cond))
                top.broken = top.broken or cond is None
            else:
                report(lineno, "elif " + ("after else" if isinstance(top, IfNode) else "without an open if"))
                structure_ok = False
        elif kw == "else":
            if rest:
                report(lineno, f"else takes nothing, got {rest!r} (elif <condition>?)")
            if isinstance(top, IfNode) and not top.has_else:
                top.branches.append(Branch(lineno, None))
                top.has_else = True
            elif isinstance(top, ForNode) and top.else_body is None:
                top.else_body = []
            else:
                report(lineno, "else without an open if or for (or a second else)")
                structure_ok = False
        elif kw in ("endif", "endfor"):
            if rest:
                report(lineno, f"{kw} takes nothing, got {rest!r}")
            if isinstance(top, IfNode if kw == "endif" else ForNode):
                stack.pop()
            else:
                opened = f"the {'if' if isinstance(top, IfNode) else 'for'} of line {top.line} is still open" if top else "no block is open"
                report(lineno, f"{kw} does not close a{'n if' if kw == 'endif' else ' for'}: {opened}")
                structure_ok = False
        elif kw == "for":
            try:
                var, ref, cond, sep, last = parse_for(rest, loop_vars(), has_section)
                node = ForNode(lineno, var, ref, cond, sep, last)
            except ValueProblem as e:
                report(lineno, f"{{% for %}}: {e}")
                node = ForNode(lineno, "", None, None, "", "", broken=True)
            body().append(node)
            stack.append(node)
        else:
            report(lineno, f"unknown tag {kw!r} (known: if, elif, else, endif, for, endfor)")

    for lineno, line in enumerate(lines[1:], start=2):
        am = ASSERT_RE.match(line.rstrip("\n"))
        if am:
            try:
                body().append(AssertNode(lineno, parse_placeholder(am.group("body"), loop_vars()), am.group("expected").strip()))
            except ValueProblem as e:
                report(lineno, f"assertion: {e}")
            continue
        if ASSERT_START_RE.search(line):
            report(lineno, "malformed assertion (an assertion is a whole line '<!-- assert <section>:<path>[|<formatter>] == <expected> -->')")
            continue
        tokens, tag_only, unclosed = _line_tokens(line)
        if unclosed:
            report(lineno, unclosed)
        for kind, content in tokens:
            if kind == "tag":
                tag(content, lineno)
            elif tag_only:
                continue
            elif kind == "text":
                body().append(content)
            else:
                try:
                    body().append(ValueNode(lineno, content, parse_placeholder(content, loop_vars())))
                except ValueProblem as e:
                    report(lineno, f"{{{{{content.strip()}}}}}: {e}")
                    body().append(ValueNode(lineno, content, None))
    for open_block in stack:
        kind = "if" if isinstance(open_block, IfNode) else "for"
        report(open_block.line, f"{kind} block not closed (no {{% end{kind} %}})")
        structure_ok = False
    return ParsedTemplate(template, rel, target, root_nodes, problems, structure_ok)


def _check_assertion(node: AssertNode, scope: Scope) -> None:
    ph = node.ph
    value = scope.value(ph)
    if ph.formatter is not None:
        got = format_value(value, ph.formatter, ph.arg, ph.locale)
        if got != node.expected:
            raise ValueProblem(f"assertion failed: {ph.source} renders {got!r}, expected {node.expected!r}")
        return
    try:
        expected = json.loads(node.expected)
    except json.JSONDecodeError as e:
        raise ValueProblem(f"assertion: expected value {node.expected!r} is not a JSON literal (quote strings)") from e
    if isinstance(value, bool) != isinstance(expected, bool) or value != expected:
        raise ValueProblem(f"assertion failed: {ph.source} is {json.dumps(value)[:80]}, expected {node.expected}")


def _label(ph: Placeholder, scope: Scope, labels: dict[str, str]) -> str:
    """The metrics path `<section>:<path>` that `ph` reads; a loop variable stands for the element `labels` ties it to."""
    if ph.section not in scope.env:
        return f"{ph.section}:{ph.path_label()}"
    steps = ph.steps
    if isinstance(scope.env[ph.section], _Entry) and steps and steps[0].kind == "key" and steps[0].key in ("key", "value"):
        steps = steps[1:]  # the key and the value of an entry both stand for the entry
    label = labels[ph.section]
    for step in steps:
        label = _join(label, step)
    return label


def _render_nodes(
    nodes: Sequence,
    scope: Scope,
    rel: str,
    problems: list[tuple[int, str]],
    mark: Callable[[str, str], str] | None = None,
    labels: dict[str, str] | None = None,
) -> str:
    """Render `nodes`; `mark(text, label)` replaces the output of each placeholder (a condition operand is never marked).

    `labels` ties every loop variable of `scope` to the metrics path of its element: `<list>[i]` (i before the filter)
    or `<object>.<key>`.
    """
    labels = {} if labels is None else labels
    out: list[str] = []

    def report(lineno: int, message: str) -> None:
        problems.append((lineno, f"{rel}:{lineno}: {message}"))

    for node in nodes:
        if isinstance(node, str):
            out.append(node)
        elif isinstance(node, ValueNode):
            if node.ph is None:
                out.append("{{" + node.source + "}}")
                continue
            try:
                text = format_value(scope.value(node.ph), node.ph.formatter, node.ph.arg, node.ph.locale)
            except ValueProblem as e:
                report(node.line, f"{{{{{node.source.strip()}}}}}: {e}")
                out.append("{{" + node.source + "}}")
                continue
            out.append(text if mark is None else mark(text, _label(node.ph, scope, labels)))
        elif isinstance(node, AssertNode):
            try:
                _check_assertion(node, scope)
            except ValueProblem as e:
                report(node.line, str(e))
        elif isinstance(node, IfNode):
            if node.broken:
                continue
            for branch in node.branches:
                try:
                    taken = branch.cond is None or evaluate(branch.cond, scope)
                except ValueProblem as e:
                    report(branch.line, f"{{% {'if' if branch is node.branches[0] else 'elif'} %}}: {e}")
                    break
                if taken:
                    out.append(_render_nodes(branch.body, scope, rel, problems, mark, labels))
                    break
        elif isinstance(node, ForNode):
            if node.broken:
                continue
            try:
                seq = scope.value(node.ref)
                if isinstance(seq, dict):
                    items: list[tuple[Step, object]] = [(Step("key", key=k), _Entry(key=k, value=v)) for k, v in seq.items()]
                elif isinstance(seq, list):
                    items = [(Step("index", index=i), item) for i, item in enumerate(seq)]
                else:
                    raise ValueProblem(f"{node.ref.source} is {json.dumps(seq)[:60]}, not a list or an object")
                bound = [(step, scope.bind(node.var, item)) for step, item in items]
                selected = [(step, s) for step, s in bound if node.cond is None or evaluate(node.cond, s)]
            except ValueProblem as e:
                report(node.line, f"{{% for %}}: {e}")
                continue
            if not selected:
                if node.else_body is None:
                    # an empty selection would render as a blank: the template must say what it means ({% else %})
                    report(node.line, f"{{% for %}}: {node.ref.source} selects no element and the block has no {{% else %}}")
                else:
                    out.append(_render_nodes(node.else_body, scope, rel, problems, mark, labels))
                continue
            seq_label = _label(node.ref, scope, labels)
            parts = [_render_nodes(node.body, s, rel, problems, mark, {**labels, node.var: _join(seq_label, step)}) for step, s in selected]
            out.append(parts[0] if len(parts) == 1 else node.sep.join(parts[:-1]) + node.last + parts[-1])
    return "".join(out)


def _ordered(problems: Sequence[tuple[int, str]]) -> list[str]:
    """Problems by line, each once (a loop body reports the same problem for every element)."""
    seen: set[str] = set()
    out = []
    for _, message in sorted(problems, key=lambda p: p[0]):
        if message not in seen:
            seen.add(message)
            out.append(message)
    return out


def render_template(
    template: Path,
    metrics: Metrics,
    root: Path,
    *,
    target_suffix: str = TARGET_SUFFIX,
    mark: Callable[[str, str], str] | None = None,
) -> Rendered:
    """Render one template; raises RenderError listing every problem with its line number.

    `target_suffix` is the suffix the target must have; `mark(text, label)` wraps the output of each placeholder.
    """
    parsed = parse_template(template, root, metrics.has_section, target_suffix=target_suffix)
    problems = list(parsed.problems)
    text = banner(parsed.rel)
    if parsed.structure_ok:
        text += _render_nodes(parsed.nodes, Scope(metrics), parsed.rel, problems, mark)
    if problems:
        raise RenderError(_ordered(problems))
    return Rendered(template, parsed.target, text if text.endswith("\n") else text + "\n")


def branch_refs(template: Path, root: Path = ROOT) -> list[str]:
    """`section:path` of every metrics value a template branches on (if and elif conditions, for lists and for
    filters), loop variables excluded, in order of appearance and each once; raises RenderError on a syntax error."""
    parsed = parse_template(template, root)
    if parsed.problems:
        raise RenderError(_ordered(parsed.problems))
    found: list[str] = []

    def add(ph: Placeholder | None, loop_vars: Collection[str]) -> None:
        if ph is not None and ph.section not in loop_vars:
            label = f"{ph.section}:{ph.path_label()}"
            if label not in found:
                found.append(label)

    def walk(nodes: Sequence, loop_vars: tuple[str, ...]) -> None:
        for node in nodes:
            if isinstance(node, IfNode):
                for branch in node.branches:
                    for ph in condition_refs(branch.cond) if branch.cond is not None else []:
                        add(ph, loop_vars)
                    walk(branch.body, loop_vars)
            elif isinstance(node, ForNode):
                add(node.ref, loop_vars)
                for ph in condition_refs(node.cond) if node.cond is not None else []:
                    add(ph, (*loop_vars, node.var))
                walk(node.body, (*loop_vars, node.var))
                walk(node.else_body or [], loop_vars)

    walk(parsed.nodes, ())
    return found


def find_templates(root: Path) -> list[Path]:
    return sorted((root / TEMPLATES_SUBDIR).glob(f"*{TEMPLATE_SUFFIX}"))


def render_all(root: Path, metrics_dir: Path) -> list[Rendered]:
    """Render every template of `root`; raises RenderError with every problem of every template."""
    templates = find_templates(root)
    if not templates:
        raise RenderError([f"no templates found in {(root / TEMPLATES_SUBDIR).as_posix()}/*{TEMPLATE_SUFFIX}"])
    metrics = Metrics(metrics_dir)
    rendered: list[Rendered] = []
    problems: list[str] = []
    for t in templates:
        try:
            rendered.append(render_template(t, metrics, root))
        except RenderError as e:
            problems.extend(e.problems)
    seen: dict[Path, Path] = {}
    for r in rendered:
        if r.target in seen:
            problems.append(f"{_rel(r.template, root)}:1: target {r.target.as_posix()} is also the target of {_rel(seen[r.target], root)}")
        seen[r.target] = r.template
    if problems:
        raise RenderError(problems)
    return rendered


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def default_metrics_dir(root: Path) -> Path:
    """autocall.results.METRICS (follows AUTOCALL_RESULTS_DIR) for this repository, <root>/results/metrics otherwise."""
    if root.resolve() == ROOT.resolve():
        from autocall.results import METRICS

        return METRICS
    return root / "results" / "metrics"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="render in memory and exit 1 if a target differs from disk")
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root (templates in docs/templates, targets relative to it)")
    parser.add_argument("--metrics-dir", type=Path, default=None, help="metrics directory (default: autocall.results.METRICS)")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    metrics_dir = (args.metrics_dir or default_metrics_dir(root)).resolve()
    try:
        rendered = render_all(root, metrics_dir)
    except RenderError as e:
        print(f"render_docs: {len(e.problems)} problem(s), nothing written (metrics: {metrics_dir})", file=sys.stderr)
        for p in e.problems:
            print(f"  {p}", file=sys.stderr)
        return 2
    stale = 0
    for r in rendered:
        path = root / r.target
        current = path.read_text(encoding="utf-8") if path.is_file() else None
        name = r.target.as_posix()
        if current == r.text:
            print(f"up to date: {name}")
            continue
        if args.check:
            stale += 1
            if current is None:
                print(f"missing: {name} (render it with `uv run python scripts/render_docs.py`)")
                continue
            diff = list(difflib.unified_diff(current.splitlines(), r.text.splitlines(), f"{name} (on disk)", f"{name} (rendered)", lineterm="", n=0))
            print(f"out of date: {name}")
            for d in diff[:40]:
                print(f"  {d}")
            if len(diff) > 40:
                print(f"  ... {len(diff) - 40} more diff lines")
        else:
            _write_atomic(path, r.text)
            print(f"wrote: {name}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
