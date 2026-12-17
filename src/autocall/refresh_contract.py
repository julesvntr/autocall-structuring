"""Contracts shared by refresh, health_check and the app; change them here only.

Standard library only: the app and the scripts import this module before anything heavy.
"""

from __future__ import annotations

import re

# Status of the last run of scripts/refresh.py, in results/.
STATUS_FILE = "refresh_status.json"

# Short record of the last failed run, deleted by the next successful run. It is committed with data/processed,
# so a `git pull` shows the failure.
REFRESH_FAILURE_FILE = "refresh_failure.json"

# A "running" status older than this is a run that died without cleaning up. On the Mac the run lock decides
# instead; the age only matters for a status that comes from GitHub, where there is no lock.
RUNNING_STALE_HOURS = 6

# Documents rendered from the staged metrics, one docs/templates/*.tmpl each; the refresh commits exactly these paths.
RENDERED_DOCS = ("README.md", "docs/fiche_produit.md", "docs/note.md", "docs/results.md", "docs/term_sheet.md")

# When a render fails, publish rewrites each existing document with its previous text under this banner instead of
# losing the weekly metrics. `shown` is the valuation date of the metrics that text was rendered from, `failed_on`
# the UTC day of the failed render.
STALE_BANNER = "> **Stale document:** it still shows the metrics of {shown} because rendering it failed on {failed_on}; see results/refresh_status.json (docs)."
# Documents written in French get the banner in French.
RENDERED_DOCS_FR = ("docs/fiche_produit.md",)
STALE_BANNER_FR = "> **Document périmé :** il présente encore les métriques arrêtées à {shown}, car son rendu a échoué le {failed_on} ; voir results/refresh_status.json (docs)."
# Either banner as the first line of a document; groups `shown` and `failed_on` for both, `fr` set for the French one.
STALE_BANNER_RE = re.compile(
    r"^> \*\*(?:Stale document:\*\* it still shows the metrics of |(?P<fr>Document périmé :)\*\* il présente encore les métriques arrêtées à )"
    r"(?P<shown>.+?)(?(fr), car son rendu a échoué le | because rendering it failed on )(?P<failed_on>\d{4}-\d{2}-\d{2})(?(fr) ; voir|; see) "
    r"results/refresh_status\.json \(docs\)\.$"
)

# What the `shown` slot says: (one valuation date, none recorded), in English and in French.
SHOWN_EN = ("valuation date {vd}", "an earlier valuation date")
SHOWN_FR = ("la date de valorisation {vd}", "une date de valorisation antérieure")


def shown_phrase(shown_valuation_date: str | None, french: bool) -> str:
    one, unknown = SHOWN_FR if french else SHOWN_EN
    return one.format(vd=shown_valuation_date) if shown_valuation_date else unknown


def shown_in_language(shown: str, french: bool) -> str:
    """`shown` rewritten in the requested language when it is one of the SHOWN_EN / SHOWN_FR phrases, else unchanged."""
    for one, unknown in (SHOWN_EN, SHOWN_FR):
        prefix = one.split("{vd}")[0]
        if shown == unknown:
            return shown_phrase(None, french)
        if shown.startswith(prefix) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", shown[len(prefix) :]):
            return shown_phrase(shown[len(prefix) :], french)
    return shown


__all__ = [
    "REFRESH_FAILURE_FILE",
    "RENDERED_DOCS",
    "RENDERED_DOCS_FR",
    "RUNNING_STALE_HOURS",
    "SHOWN_EN",
    "SHOWN_FR",
    "STALE_BANNER",
    "STALE_BANNER_FR",
    "STALE_BANNER_RE",
    "STATUS_FILE",
    "shown_in_language",
    "shown_phrase",
]
