"""Build the one-page site into site/dist from results/metrics, site/templates and site/static.

Usage:
  uv run --frozen python scripts/build_site.py            # build; write site/dist and the private manifest site/build/manifest.json
  uv run --frozen python scripts/build_site.py --draft    # a working build without site/config.json: the lines that need
                                                          # base_url or linkedin_url are dropped and .draft marks the output
  uv run --frozen python scripts/build_site.py --check    # build in memory; exit 1 if the output folder differs from it
  options: --metrics-dir DIR (default autocall.results.METRICS, which follows AUTOCALL_RESULTS_DIR; the refresh status is
           read from DIR/../refresh_status.json), --out DIR (default site/dist), --manifest FILE (default
           site/build/manifest.json; never derived from --out, and refused inside the --out folder, which is published,
           however the path is spelled: another case on a case-insensitive disk included),
           --config FILE (default site/config.json: {"base_url": ..., "linkedin_url": ...}, each null or an https:// URL;
           only the default file may be missing, which leaves both unset)

Exit codes: 0 built (or up to date with --check); 1 --check found a difference; 2 the build failed or an option is refused:
every problem is printed and nothing is written.

`build` renders the page and the public README, then runs the guards of scripts/site_guards.py on everything it would publish.

The manifest lists `{"text", "label"}` for every number the build prints, `label` being `<section>:<path>` (a chart axis
graduation carries the label of its series, suffixed `#axis`). It is private: never in the output folder, never published.
"""

from __future__ import annotations

import argparse
import fnmatch
import html
import json
import os
import re
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import date
from pathlib import Path

import render_docs as rd
import site_charts as sc
import site_guards as sg
from autocall.refresh_contract import STATUS_FILE
from refresh import DATED_SECTIONS, post_checks
from site_allowlist import AllowlistedMetrics, allowlist_problems, load_allowlist
from site_share_image import ShareValues, draw_share_image

ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = ROOT / "site"
DIST = SITE_DIR / "dist"
MANIFEST = SITE_DIR / "build" / "manifest.json"
CONFIG_FILE = SITE_DIR / "config.json"

# Every file the output folder may hold once published; publish_site.py copies these and nothing else.
PUBLISH_PATTERNS = ("index.html", "README.md", ".nojekyll", "og.png", "assets/site.css", "assets/favicon.svg", "assets/fonts/*.woff2", "assets/fonts/OFL.txt")
# Published static files exempt from the text guards: binary fonts, and the licence notice of a third party, kept verbatim.
GUARD_EXEMPT = ("assets/fonts/*.woff2", "assets/fonts/OFL.txt")
# Marks a draft build, which is never published.
DRAFT_MARKER = ".draft"

# Metrics files outside the valuation-date check: the surrogate's training and the engine benchmark have no market date, and
# the teachers' training and their anchors are run by hand, not by the refresh.
EXEMPT = ("surrogate", "engine", "teachers", "teacher_anchors")

# (output file, template, target suffix, escape the placeholder outputs): the README is Markdown, not HTML.
PAGES = (("index.html", "index.html.tmpl", ".html", True), ("README.md", "README.md.tmpl", ".md", False))
CHART_SLOT = re.compile(r"<!-- chart:([a-z-]+) -->")
SCRIPT_SLOT = "<!-- script:site.js -->"
# Configuration token -> field of SiteConfig.
CONFIG_TOKENS = {"@@BASE_URL@@": "base_url", "@@LINKEDIN_URL@@": "linkedin_url"}
LEFTOVER_TOKEN = re.compile(r"@@(?:\w+@@)?")
# CSS that fetches from another origin, in any case: url(//...) or url(https://...), @import, and an image-set() candidate
# written as a URL or a quoted string (image-set("https://..." 1x), image-set(//... 1x)). Run on the unescaped text.
EXTERNAL_REFERENCE = re.compile(r"""url\(\s*['"]?(?:https?:)?//|@import|image-set\([^;{}]*?(?<=[\s,('"])(?:https?:)?//""", re.IGNORECASE)

# Fields of the share image and the reference each is read from (site/allowlist.json lists the five keys).
SHARE_REFS = (
    ("coupon_quoted", "pricing:coupon_quoted|pct:2"),
    ("coupon_barrier", "pricing:spec.coupon_barrier|pct:0"),
    ("protection_barrier", "pricing:spec.protection_barrier|pct:0"),
    ("maturity_years", "pricing:spec.maturity_years|int"),
    ("valuation_date", "pricing:valuation_date|date:long"),
)


class BuildError(Exception):
    """The site could not be built; `problems` lists every reason, each naming its file, key or setting."""

    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__("\n".join(self.problems))


# Configuration
@dataclass(frozen=True)
class SiteConfig:
    """The two URLs of the published page; None when not set yet (a draft build only). ValueError on any other value."""

    base_url: str | None
    linkedin_url: str | None

    def __post_init__(self):
        for f in fields(self):
            url = getattr(self, f.name)
            if url is not None and not (isinstance(url, str) and url.startswith("https://")):
                raise ValueError(f"{f.name} must be null or an https:// URL, not {url!r}")
        if self.base_url is not None and not self.base_url.endswith("/"):
            raise ValueError(f"base_url must end with '/' (the page is its index.html), not {self.base_url!r}")


def load_config(path: Path = CONFIG_FILE, *, required: bool = False) -> SiteConfig:
    """The configuration of `path`, `{"base_url": ..., "linkedin_url": ...}`; both unset when the file does not exist, unless
    `required` (a file named on the command line: a typo must not pass for an unset configuration).
    BuildError on a missing required file, an unreadable file, an unknown key or a value SiteConfig refuses."""
    path = Path(path)
    if not path.exists():
        if required:
            raise BuildError([f"{path}: not found (passed with --config; only the default site/config.json may be missing)"])
        return SiteConfig(None, None)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise BuildError([f"{path}: unreadable ({e})"]) from e
    names = [f.name for f in fields(SiteConfig)]
    if not isinstance(data, dict) or set(data) - set(names):
        raise BuildError([f"{path}: expected an object with the keys {', '.join(names)} only"])
    try:
        return SiteConfig(*(data.get(name) for name in names))
    except ValueError as e:
        raise BuildError([f"{path}: {e}"]) from e


# Inputs
def _read_json(path: Path, problems: list[str]) -> object | None:
    """The JSON of `path`, or None with the reason added to `problems`."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        problems.append(f"{path.name} not found in {path.parent}")
    except (OSError, ValueError) as e:  # ValueError: JSONDecodeError and UnicodeDecodeError
        problems.append(f"{path.name} is unreadable ({e})")
    return None


JSON_TYPES = {list: "a list", str: "a string", int: "a number", float: "a number", bool: "a boolean", type(None): "null"}


def _metrics_documents(metrics_dir: Path) -> tuple[dict[str, dict], list[str]]:
    """Every *.json of `metrics_dir` (EXEMPT included) that parses to a JSON object, by section name, and a named problem for
    each other one: unreadable, not UTF-8, not valid JSON, or a JSON value that is not an object."""
    documents: dict[str, dict] = {}
    problems: list[str] = []
    for path in sorted(Path(metrics_dir).glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except OSError as e:
            problems.append(f"metrics file {path.name} is unreadable ({e})")
            continue
        except ValueError as e:  # JSONDecodeError, and UnicodeDecodeError for a file that is not UTF-8
            problems.append(f"metrics file {path.name} is not valid JSON ({e})")
            continue
        if not isinstance(data, dict):
            problems.append(f"metrics file {path.name} is not a JSON object (it holds {JSON_TYPES.get(type(data), type(data).__name__)})")
            continue
        documents[path.stem] = data
    return documents, problems


def _inputs(metrics_dir: Path, status_file: Path) -> tuple[list[str], bool]:
    """`check_inputs` and whether a metrics file is malformed (the build then stops before anything else reads the metrics)."""
    metrics_dir = Path(metrics_dir)
    documents, problems = _metrics_documents(metrics_dir)
    malformed = bool(problems)
    known = {"calibration", "pricing", "backtest", *DATED_SECTIONS, *EXEMPT}
    for path in sorted(metrics_dir.glob("*.json")):
        if path.stem not in known:
            problems.append(f"metrics file {path.name} is unknown: its valuation date would go unchecked (add it to DATED_SECTIONS of scripts/refresh.py or to EXEMPT)")

    def document(name: str) -> dict | None:
        """The object of <name>.json; None, and a problem when the file is missing (a malformed file is already named)."""
        if not (metrics_dir / f"{name}.json").is_file():
            problems.append(f"{name}.json not found in {metrics_dir}")
        return documents.get(name)

    calibration = document("calibration")
    pricing = document("pricing")
    others = {name: documents.get(name) for name in DATED_SECTIONS if (metrics_dir / f"{name}.json").is_file()}
    try:
        valuation_date = date.fromisoformat(pricing["valuation_date"]) if isinstance(pricing, dict) else None
    except (KeyError, TypeError, ValueError):
        problems.append("pricing.json: valuation_date is missing or not an ISO date")
        valuation_date = None
    if valuation_date is not None and isinstance(calibration, dict) and all(isinstance(doc, dict) for doc in others.values()):
        check = post_checks(calibration, pricing, valuation_date, None, others)["valuation_dates"]
        if not check["passed"]:
            problems.append(f"valuation_dates: {check['detail']}")

    status = _read_json(Path(status_file), problems)
    if status is not None:
        docs = status.get("docs") if isinstance(status, dict) else None
        if not isinstance(docs, dict) or "status" not in docs:
            problems.append(f"{Path(status_file).name}: docs.status is missing")
        elif docs["status"] == "stale":
            problems.append(f"{Path(status_file).name}: docs.status is stale (a document of the last refresh failed to render; see scripts/refresh.py)")
    return problems, malformed


def check_inputs(metrics_dir: Path, status_file: Path) -> list[str]:
    """What forbids building from `metrics_dir`, empty when nothing does.

    Every *.json is a UTF-8 JSON object; every file is calibration, pricing, backtest, in DATED_SECTIONS or in EXEMPT (so a new
    file gets a date check); the post-check `valuation_dates` of refresh.py passes; `docs.status` of `status_file` is not "stale".
    """
    return _inputs(metrics_dir, status_file)[0]


# Build
def _part_matches(part: str, wanted: str) -> bool:
    """fnmatch of one path part, except that a part starting with '.' only matches a pattern part that also starts with '.'."""
    return (wanted.startswith(".") or not part.startswith(".")) and fnmatch.fnmatchcase(part, wanted)


def is_published(rel: str, patterns: Sequence[str] = PUBLISH_PATTERNS) -> bool:
    """True when the '/'-separated path `rel` matches a pattern part by part (a `*` must not cross a '/').

    A hidden part never matches a wildcard: an AppleDouble file such as assets/fonts/._Inter-Regular.woff2 can carry the URL a
    file was downloaded from, so it is not published; .nojekyll is, by name."""
    parts = rel.split("/")
    for pattern in patterns:
        pattern_parts = pattern.split("/")
        if len(parts) == len(pattern_parts) and all(_part_matches(part, wanted) for part, wanted in zip(parts, pattern_parts)):
            return True
    return False


def _stop(problems: Sequence[str]) -> None:
    if problems:
        raise BuildError(problems)


def build(metrics_dir: Path, site_dir: Path, config: SiteConfig, *, draft: bool, status_file: Path) -> tuple[dict[str, bytes], list[dict]]:
    """The files of the output folder (relative path -> bytes) and the manifest entries `{"text", "label"}` in printing order.
    BuildError listing every problem; nothing is written here."""
    metrics_dir, site_dir = Path(metrics_dir), Path(site_dir)
    manifest: list[dict] = []
    files: dict[str, bytes] = {}

    def marker(escape: bool) -> Callable[[str, str], str]:
        """The `mark` of render_template: records the text and its label, returns it (escaped if `escape`) between the marks."""

        def mark(text: str, label: str) -> str:
            manifest.append({"text": text, "label": label})
            return sg.mark(html.escape(text) if escape else text)

        return mark

    mark_html = marker(True)

    def chart_fmt(value: object, formatter: str, arg: str | None, label: str) -> str:
        return mark_html(rd.format_value(value, formatter, arg), label)

    # A malformed metrics file stops the build before the readers below (allowlist, raw values) open it
    problems, malformed = _inputs(metrics_dir, status_file)
    if malformed:
        _stop(problems)
    try:
        allowlist = load_allowlist(site_dir / "allowlist.json")
    except (OSError, json.JSONDecodeError) as e:
        raise BuildError([*problems, f"allowlist.json is unreadable ({e})"]) from e
    problems += [f"allowlist.json lists a raw third-party value: {p}" for p in allowlist_problems(allowlist)]
    metrics = AllowlistedMetrics(metrics_dir, allowlist)
    for name in allowlist:
        try:
            metrics.section(name)
        except rd.ValueProblem as e:
            problems.append(str(e))
    _stop(problems)

    # Rendering, and the banner check
    root = site_dir.parent
    texts: dict[str, str] = {}
    for out_name, template_name, suffix, escape in PAGES:
        template = site_dir / "templates" / template_name
        try:
            text = rd.render_template(template, metrics, root, target_suffix=suffix, mark=marker(escape)).text
        except rd.RenderError as e:
            problems.extend(e.problems)
            continue
        head = rd.banner(template.resolve().relative_to(root.resolve()).as_posix())
        if not text.startswith(head):
            problems.append(f"{out_name}: the banner of scripts/render_docs.py is missing from the rendering of {template_name}")
            continue
        texts[out_name] = text[len(head) :]
    _stop(problems)

    # Charts and the optional inline script
    def draw(slot: re.Match) -> str:
        name = slot.group(1)
        if name not in sc.CHARTS:
            problems.append(f"index.html: {slot.group(0)} names no chart of scripts/site_charts.py")
            return slot.group(0)
        try:
            return sc.CHARTS[name](metrics, chart_fmt)
        except (sc.ChartError, rd.ValueProblem) as e:
            problems.append(f"chart {name}: {e}")
            return slot.group(0)

    page = CHART_SLOT.sub(draw, texts["index.html"])
    js: str | None = None
    slots = page.count(SCRIPT_SLOT)
    if slots > 1:
        problems.append(f"index.html: {SCRIPT_SLOT} may stand once in the template, found {slots} times")
    elif slots == 1:
        script_file = site_dir / "static" / "site.js"
        if script_file.is_file():
            js = script_file.read_text(encoding="utf-8")
            page = page.replace(SCRIPT_SLOT, f"<script>\n{js.rstrip()}\n</script>")
        else:
            problems.append(f"index.html: {SCRIPT_SLOT} stands in the template but {script_file} does not exist")
    texts["index.html"] = page

    # Numbers, on the marked text and before the configured URLs (which may hold digits)
    raw = sg.raw_values(metrics_dir)
    for name, text in texts.items():
        for number in dict.fromkeys(sg.untraced_numbers(text)):
            problems.append(f"{name}: untraced number {number} (typed in a template or a chart, not read from an allowlisted key)")
        for leak in sg.find_raw_leaks(sg.scannable_text(text, include_code=True), raw):
            problems.append(f"{name}: raw third-party value {leak}")

    # Configured URLs, or a draft without the lines that need them
    unset: set[str] = set()
    if draft:
        for name, text in texts.items():
            texts[name] = "".join(line for line in text.splitlines(keepends=True) if not any(token in line for token in CONFIG_TOKENS))
        files[DRAFT_MARKER] = b""
    else:
        for out_name, _, _, escape in PAGES:
            for token, field in CONFIG_TOKENS.items():
                url = getattr(config, field)
                if url is not None:
                    texts[out_name] = texts[out_name].replace(token, html.escape(url) if escape else url)
        for token, field in CONFIG_TOKENS.items():
            if getattr(config, field) is None:
                unset.add(token)
                problems.append(f"{field} is not set in the configuration (--config, default site/config.json): a publishable build needs it; --draft drops the lines that use it")
    for name, text in texts.items():
        for token in dict.fromkeys(LEFTOVER_TOKEN.findall(text)):
            if token not in unset:
                problems.append(f"{name}: {token} is left after the configuration (a sentinel of the template, or a token no setting fills)")

    # Forbidden content
    allowed = [url for url in (config.base_url, config.linkedin_url) if url is not None]
    for name, text in texts.items():
        text = sg.unmark(text)
        problems += [f"{name}: {p}" for p in sg.find_forbidden(text, allowed_urls=allowed)]
        if EXTERNAL_REFERENCE.search(html.unescape(text)):
            problems.append(f"{name}: external resource (url(//...) or @import)")
        if name == "index.html":
            problems += [f"{name}: {p}" for p in sg.find_script_problems(text, checked=[] if js is None else [js])]
        files[name] = text.encode("utf-8")
    if js is not None:
        problems += [f"site.js: {p}" for p in sg.find_js_problems(js)]

    # Static files
    static = site_dir / "static"
    for path in sorted(p for p in static.rglob("*") if p.is_file()):
        rel = "assets/" + path.relative_to(static).as_posix()
        if not is_published(rel):
            continue
        data = path.read_bytes()
        if not is_published(rel, GUARD_EXEMPT):
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                problems.append(f"{rel}: not UTF-8 text")
            else:
                problems += [f"{rel}: {p}" for p in sg.find_forbidden(text)]
                problems += [f"{rel}: code comment {c[:60]}" for c in sg.find_code_comments(text)]
                if EXTERNAL_REFERENCE.search(text):
                    problems.append(f"{rel}: external resource (url(//...) or @import)")
        files[rel] = data

    # Share image
    values: dict[str, str] = {}
    for field, ref in SHARE_REFS:
        ph = rd.parse_placeholder(ref)
        label = f"{ph.section}:{ph.path_label()}"
        try:
            text = rd.format_value(metrics.value(ph), ph.formatter, ph.arg, ph.locale)
        except rd.ValueProblem as e:
            problems.append(f"og.png: {label}: {e}")
            continue
        if not text.strip():
            problems.append(f"og.png: {label} formats to an empty text")
            continue
        values[field] = text
        manifest.append({"text": text, "label": label})
    if len(values) == len(SHARE_REFS):
        try:
            files["og.png"] = draw_share_image(ShareValues(**values))
        except ValueError as e:
            problems.append(f"og.png: {e}")

    files[".nojekyll"] = b""
    _stop(problems)
    return dict(sorted(files.items())), manifest


# Output
def _foreign_files(folder: Path) -> list[str]:
    """The files of `folder` that no build writes (neither a published path nor the draft marker), in path order."""
    foreign = []
    for path in sorted(folder.rglob("*")):
        if path.is_dir() and not path.is_symlink():
            continue
        rel = path.relative_to(folder).as_posix()
        if rel != DRAFT_MARKER and not is_published(rel):
            foreign.append(rel)
    return foreign


def write_dist(files: Mapping[str, bytes], out_dir: Path) -> None:
    """Write `files` into `<out_dir>.tmp`, then replace `out_dir` by it.

    BuildError, with nothing touched, when `out_dir` or a leftover `<out_dir>.tmp` is not a folder or holds a file no build writes:
    `--out` accepts any path, and only the output of an earlier build may be deleted.
    """
    out_dir = Path(out_dir)
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    for folder in (out_dir, tmp):
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise BuildError([f"{folder} is not a folder: not replaced"])
        foreign = _foreign_files(folder) if folder.exists() else []
        if foreign:
            raise BuildError([f"{folder} holds {foreign[0]}, which no build writes: not replaced (move or delete it by hand)"])
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for rel, data in files.items():
        path = tmp / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)


def _differences(files: Mapping[str, bytes], out_dir: Path) -> list[str]:
    """How `out_dir` differs from `files`: missing, extra or changed files, in path order."""
    if not out_dir.is_dir():
        return [f"missing: {out_dir}"]
    on_disk = {p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file()}
    found = []
    for rel in sorted(set(files) | on_disk):
        if rel not in on_disk:
            found.append(f"missing: {rel}")
        elif rel not in files:
            found.append(f"not built: {rel}")
        elif (out_dir / rel).read_bytes() != files[rel]:
            found.append(f"out of date: {rel}")
    return found


def _ancestor_is_the_same_folder(path: Path, folder: Path) -> bool:
    """True when `path` or an existing ancestor of it is the same directory as `folder` (os.path.samefile, so another case on a
    case-insensitive disk such as APFS is the same folder). False when `folder` does not exist yet."""
    for candidate in (path, *path.parents):
        try:
            if os.path.samefile(candidate, folder):
                return True
        except OSError:  # candidate or folder does not exist (yet), or cannot be read
            continue
    return False


def _inside_folder(path: Path, folder: Path) -> bool:
    """True when `path` is `folder` or lies under it, as written, once case-folded (`Path.resolve` does not normalise case on a
    case-insensitive disk) or through an ancestor that is the same directory as `folder`."""
    if path == folder or folder in path.parents:
        return True
    folded, folded_folder = Path(str(path).casefold()), Path(str(folder).casefold())
    return folded == folded_folder or folded_folder in folded.parents or _ancestor_is_the_same_folder(path, folder)


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draft", action="store_true", help="build without the configured URLs: their lines are dropped and .draft marks the output")
    parser.add_argument("--check", action="store_true", help="build in memory and exit 1 if the output folder differs")
    parser.add_argument("--metrics-dir", type=Path, default=None, help="metrics directory (default: autocall.results.METRICS); the status file is read beside it")
    parser.add_argument("--out", type=Path, default=DIST, help="output folder (default: site/dist)")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="private manifest file (default: site/build/manifest.json); refused inside --out")
    parser.add_argument("--config", type=Path, default=None, help="configuration file (default: site/config.json, which may be missing; a file named here must exist)")
    args = parser.parse_args(argv)
    metrics_dir = (args.metrics_dir or rd.default_metrics_dir(ROOT)).resolve()
    out = args.out.resolve()
    manifest_path = args.manifest.resolve()
    try:
        if _inside_folder(manifest_path, out):
            raise BuildError([f"--manifest {manifest_path} lies inside the output folder {out}: the manifest is private and that folder is published"])
        config = load_config(args.config or CONFIG_FILE, required=args.config is not None)
        files, manifest = build(metrics_dir, SITE_DIR, config, draft=args.draft, status_file=metrics_dir.parent / STATUS_FILE)
        if args.check:
            differences = _differences(files, out)
            for d in differences:
                print(d)
            if not differences:
                print(f"up to date: {out}")
            return 1 if differences else 0
        write_dist(files, out)
        _write_atomic(manifest_path, json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    except BuildError as e:
        print(f"build_site: {len(e.problems)} problem(s), nothing written (metrics: {metrics_dir})", file=sys.stderr)
        for p in e.problems:
            print(f"  {p}", file=sys.stderr)
        return 2
    print(f"wrote: {out} ({len(files)} files{', draft' if args.draft else ''}) and {manifest_path} ({len(manifest)} numbers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
