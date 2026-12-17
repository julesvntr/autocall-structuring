# Data sources

Reference for the data layer (`src/autocall/data`, `scripts/fetch_data.py`).
Unless a date says otherwise, everything below was checked against the live sources on 2026-10-26;
the figures of the verification log are the ones I observed that day.
Processed-file formats are in `docs/design.md` ("Living data").

## Summary

| Need | Source | Adapter | History | Update lag | Access | Terms (plain words) |
|---|---|---|---|---|---|---|
| Option settlements by strike (OESX, productId 69660) | Eurex website statistics endpoint | `eurex_api` | rolling window, about 21 business dates (the oldest listed date already answers empty) | T+1 | free, no login, undocumented | website data; redistribution not granted |
| Dividend futures settlements (FEXD, productId 54036; December contract = full year, March/June/September = year to date) | same endpoint, overview payload | `eurex_api` | same window | T+1 | free, undocumented | same |
| Index futures settlements (FESX, productId 34652), the cross-check of the parity forwards | same endpoint, overview payload | `eurex_api` | same window (one date shorter than OESX in the first archive) | T+1 | free, undocumented | same |
| SX5E closes 1986-2016 | STOXX `hbrbcpe.txt` (frozen) | `stoxx_files` via `backtest.history` | 1986-12-31 to 2016-10-04 | none (frozen) | free | STOXX Conditions of Use: historical values are Restricted Data |
| SX5E / SX5T closes, last 3 months (official) | STOXX `h_3msx5e.txt`, `h_3msx5t.txt` | `stoxx_files` | rolling 3 months | T+1 | free | same; the 3-month window matches the "guest" tier of the STOXX help page, storing it does not |
| SX5E closes 2007+ | Yahoo `^STOXX50E` through yfinance | `yahoo` | 2007-03-30+ | same evening (live bar intraday) | free, unofficial | Yahoo terms: personal use, no redistribution |
| SX5T closes 1986-2015 | Yahoo `SX5T.Z` | `yahoo` | 1986-12-31 to 2015-12-17, then only a live quote | frozen | free, unofficial | same |
| Worst-of basket closes (TotalEnergies, LVMH, Sanofi) | Yahoo `TTE.PA`, `MC.PA`, `SAN.PA` through yfinance | `yahoo` | 2000-01-03+ | same evening (live bar intraday) | free, unofficial | same |
| Implied-vol term structure | STOXX `h_v2tx.txt`, `h_v6i1.txt` .. `h_v6i8.txt` | `stoxx_files` | 1999-01-04+ | T+1 | free, undocumented path | Restricted Data |
| Index dividend points | STOXX `h_sx5edd.txt` | `stoxx_files` | 2015-12-18+ | same day | free, undocumented | proprietary index data |
| Risk-free curve | ECB Data Portal, dataflow `YC` (AAA and all-issuers Svensson spot) | `ecb` | 2004-09-06+ | T+1 (published 12:00 CET) | free, documented SDMX API | free reuse with attribution "Source: ECB" |
| Short rate | ECB dataflow `EST` (euro short-term rate) | `ecb` | 2019-10-01+ | T+1 | free, documented | same |
| Public term sheets of issued autocallables (benchmark) | SEC EDGAR filings, issuer product pages | by hand into `data/reference/public_terms.json` | per document | none | free; SEC requires a declared User-Agent | public documents; no local copy kept |
| PRIIPs regulatory text (risk and cost estimate) | FCA Handbook (UK onshored copy) read; EUR-Lex not retrievable automatically | read by hand, cited in `autocall.analysis.priips.RTS_REFERENCE` | 2017 text as amended | none | free | public law texts |

Processed outputs (`data/processed/`): `sx5e_history.csv`, `sx5t_history.csv`,
`vstoxx_term_structure.csv`, `ecb_yield_curve.csv`, `ecb_estr.csv`,
`sx5e_dividend_points.csv`, `fexd_settlements.csv`, `fesx_settlements.csv`, `basket_closes.csv`
(schema below, section "Processed file `basket_closes.csv`"), plus `sx5e_history_checks.json` and the
vendor-revision log `build_checks.json`, written by every build (an empty `revisions` list until
a vendor revises a row already on disk; `autocall.data.store` module docstring). The calibrated
market records `market_<YYYYMMDD>.json`, full or compact, are written by the calibration, not by
the build (section "Calibrated market records"). Hand-entered reference facts live in
`data/reference/` (section "Public term sheets").

## Eurex website statistics endpoint (OESX, FEXD, FESX)

- URL: `https://www.eurex.com/api/v1/overallstatistics/<productId>?busdate=YYYYMMDD&filtertype=overview`
  and `...&filtertype=detail&productdate=<expiry YYYYMMDD>&busdate=YYYYMMDD&contracttype=M`.
  Without `busdate` the overview is the latest business date.
- Format: JSON. Overview: `header` (`underlyingClosingPrice`, `volume`, `openInterest`,
  `putCallRatio`, `tradingDates` as `"dd-mm-yyyy 12:00"` newest first), `meta`
  (`productCode`, `isin`, `productType`), `dataRows` (one per expiry: `date`,
  `contractType` M/W/E, volumes and open interest; for futures also `dSettle`, OHLC,
  `openInt`). Detail (options): `dataRowsCall` / `dataRowsPut` with `strike`, `dSettle`,
  `openInterest`, `volume`, `open/high/low/last`.
- Coverage: the header lists 21 dates, but the oldest already returns HTTP 200 with an
  empty header (no `dataRows`): effective depth 20 business dates. History exists only
  from the day the archive started (2026-09-28 for OESX and FEXD, 2026-10-23 for the
  original snapshot). A weekly job keeps a 21-day overlap; a gap longer than four weeks
  loses days for good.
- Spot: the overview header `underlyingClosingPrice` is filled for the latest business
  date but is 0.0 on most past dates (11 of 14 archived dates on 2026-10-26, and live
  for busdate 20261022); where it is filled it equals the official STOXX close. The
  spot of an archived snapshot must therefore come from `sx5e_history.csv`
  (`eurex_api.official_close`). `autocall.market.eurex.load_eurex` takes the header spot
  when it is positive and otherwise falls back to the official close of the valuation date
  in `sx5e_history.csv` (`autocall.market.eurex.official_close`); with neither it raises
  rather than return a zero spot, and `EurexData.spot_source` records which one was used
  (`eurex_overview` or `sx5e_history`).
- FEXD detail call: returns `{"header": {"date": null, "contractType": null}}` for
  futures, so settlements are taken from the overview (`dSettle` per maturity, 14 rows
  on 2026-10-23: annual December contracts to 2035 plus quarterlies). Values carry
  float noise (172.30000000000007) on a 0.1 tick and are rounded to 2 decimals.
- FEXD reading (`autocall.market.dividends`): the December contract of year Y settles on the
  index dividend points with an ex-date in (E_{Y-1}, E_Y], E_Y the third Friday of December of Y;
  the March, June and September contracts of Y are year to date, the points gone ex from
  E_{Y-1} to their expiry. This reading is my interpretation of the settlements (on
  2026-10-23 the three 2027 quarterlies were increasing and below the December 2027 contract); the
  code checks it every run against the realised STOXX points of the last complete year
  (`quarterly_reading`) and falls back to the historical seasonal profile when the quarterlies
  are not increasing up to the December settlement. No Eurex contract specification is cited
  for it in the code.
- FESX (EURO STOXX 50 index futures), productId 34652: it answers with `productCode` FESX and
  ISIN DE0009652388 (checked on 2026-10-27). The id was noted as the `data-product` attribute of
  the Eurex product page; I only checked that it answers FESX, not the attribute itself.
  Same shape as FEXD: the overview
  carries `dSettle` per quarterly maturity (12 maturities, from the next quarter to about three
  years ahead, integer index points, on 2026-10-23) and the detail call returns an empty header
  (checked 2026-10-27), so only `fesx_overview.json` is archived per business date. The FESX
  window was one date shorter than OESX in the first archive (2026-09-28 answered empty), so
  `fesx_settlements.csv` starts on 2026-09-29. Its header `underlyingClosingPrice` equalled the
  official SX5E close on every archived date compared (an independent spot source, not wired).
  Read by `autocall.market.dividends.fesx_minus_parity` (futures against the parity forwards).
- Archive: `data/raw/eurex/<busdate>/overview.json`, `oesx_<expiry>.json` (monthly
  expiries only, same layout as the original snapshot so `autocall.market.eurex`
  reads any date unchanged), `fexd_overview.json`, `fesx_overview.json`, `manifest.json`. Files of the
  2026-10-23 snapshot that predate the package get manifest entries with null
  status/fetched_at and a measured sha256. `overview.json` is written last: a run
  interrupted in the middle of the 28 expiry requests leaves a folder without it, which
  `fetch_missing_days` treats as not archived (it also re-fetches a folder whose
  overview lists an expiry with no file) and `autocall.market.eurex` does not list as a
  snapshot, so a short chain set is never read as a complete surface. An archived file is never
  rewritten (`store.write_raw` with `immutable`): a past
  busdate answers with other bytes than when it was the latest (the header spot is 0.0 on most
  past dates, the `tradingDates` window has moved), so `fetch --source eurex --as-of <archived
  date>` keeps every file already archived and its manifest entry (`FetchReport.files_kept`,
  "kept as archived") and only completes the files missing from an interrupted run. The manifest
  records the URL actually requested: the newest date's `overview.json` is the listing
  fetched without `busdate`; entries written before 2026-10-30 name a `busdate` URL instead
  (the archive is not rewritten to correct them).
- Terms: Eurex website data, described as 15 minutes delayed on the product page;
  settlement values are final end-of-day. Redistribution not granted; raw files stay
  git-ignored.
- Failure modes seen: none on 2026-10-26 (latency 0.1 to 2.6 s per call). Health check:
  latest overview must parse with `tradingDates` and `dataRows`, last date within 10
  business days.
- Paid replacement: Databento `XEUR.EOBI` (below).

## STOXX files

Folder `https://www.stoxx.com/document/Indices/Current/HistoricalData/`. All files are
plain text `Date;Symbol;Indexvalue`, dates `dd.mm.yyyy`, decimal point; the 3-month files
carry a trailing `;`; `hbrbcpe.txt` is a wide table with three header lines (parsed by
`autocall.backtest.history.read_stoxx_file`). No `Last-Modified` or `ETag`: the whole file
is re-downloaded each run and compared by sha256.

| File | Content | Verified 2026-10-26 |
|---|---|---|
| `h_v2tx.txt` | VSTOXX 30-day, daily | 200, 169,152 B, 7,081 lines, 04.01.1999 18.2033 .. 23.10.2026 21.9152 |
| `h_v6i1.txt` .. `h_v6i8.txt` | VSTOXX sub-indices 1M, 2M, 3M, 6M, 9M, 12M, 18M, 24M | all 200, 152 to 169 KB, all end 23.10.2026; V6I1 and V6I3 have missing days (V6I1 holds one row with an empty value, 21.06.2006, skipped by the parser) |
| `h_3msx5e.txt` | SX5E price, last 3 months | 200, 1,674 B, 67 lines, 24.07.2026 6280.94 .. 23.10.2026 6068.22 |
| `h_3msx5t.txt` | SX5T net return, last 3 months | 200, 1,740 B, 24.07.2026 15592.54 .. 23.10.2026 15095.99 |
| `h_sx5edd.txt` | SX5E distribution points, cumulative since 18.12.2015 (0.00), never reset | 200, 70,148 B, 2,787 lines, last 26.10.2026 1422.57 (same-day update) |
| `hbrbcpe.txt` | blue-chip price indices 1986-12-31 to 2016-10-04 (frozen) | 200, 688,500 B, 7,677 lines (the project keeps its copy) |

- SX5T is the EURO STOXX 50 **net** return index (gross return is SX5GT); Yahoo `SX5T.Z`
  reproduces the frozen `hbrbcte.txt` values (804.28 on 1986-12-31, 6296.90 on
  2015-12-17) and stops there. No free source covers SX5T from 2015-12-18 to 2026-07-23;
  `sx5t_history.csv` carries that gap openly.
- Yahoo `^STOXX50E` equals the official 3-month file on all 66 common days
  (2026-07-24 to 2026-10-23, max relative difference 0.0). On the 2007-2016 overlap with
  the frozen file it disagrees on 10 of 2,380 days (largest relative difference, against the
  frozen file's value, and dates in `sx5e_history_checks.json: overlap_yahoo_vs_stoxx_file`): on 24.12.2007, 24.12.2008 and 31.12.2008 (SIX closed, Eurex
  open) Yahoo repeats the previous close, and on seven other days it holds a wrong value
  (2631.98 printed three times in July 2011). The frozen file wins by precedence there.
  Over the Yahoo-only span 2016-10-05 to 2026-07-23 (2,460 rows) no free source can
  cross-check the values; in that span Yahoo has no bar on SIX-only holidays and no exact
  repeat of the previous close, so the two failure patterns seen in 2007-2008 do not
  recur, but isolated wrong prints of the 2011 kind would go unnoticed.
- Terms: STOXX Conditions of Use (page dated 2026-07-07):
  historical index values are "Restricted Data" reserved to licensees; storing them to
  build a historical database, automated downloading and any redistribution are not
  permitted; the public help page grants guests three months and registered users one
  year. The open files are therefore an undocumented exposure that STOXX can close at
  any time (the full-history `h_sx5e.txt` / `h_sx5t.txt` already redirect to a login).
  The compliant route is a STOXX historical-data licence (price unpublished,
  customersupport@iss-stoxx.com). Internet Archive holds 200-captures of `hbrbcpe.txt`
  (2016 to 2025) and `h_v2tx.txt` (2020 to 2026) but nothing for `h_sx5edd.txt`.
- Health check: `h_3msx5e.txt` (1.7 KB) must answer 200, parse, and end within 10
  business days; a 302 to the login page is the expected failure signature.

## Yahoo Finance through yfinance

- Access: `yfinance.Ticker(symbol).history(period="max", interval="1d", auto_adjust=False)`
  (yfinance 1.7.0, added to `pyproject.toml`). yfinance impersonates a browser; plain
  `curl` from this host gets HTTP 429 on every Yahoo chart URL.
- Symbols: `^STOXX50E` (SIX feed, exchange ZRH, time zone Europe/Zurich, 4,907 daily
  bars 2007-03-30 to 2026-10-26 on 2026-10-26), `SX5T.Z` (7,392 bars: 1986-12-31 to
  2015-12-17, then a single live bar), and the worst-of stocks of
  `autocall.analysis.config.BASKET`: `TTE.PA`, `MC.PA`, `SAN.PA` (Euronext Paris, exchange
  PAR, time zone Europe/Paris, 6,890 bars each from 2000-01-03 on 2026-10-26, the last one
  the live session). `fetch` archives `^STOXX50E` and the three stocks (`yahoo.DEFAULT_SYMBOLS`)
  every run; `SX5T.Z`, frozen since 2015-12-17 (`yahoo.FROZEN_SYMBOLS`), only when no archive of
  it exists (`yahoo.fetch_frozen_if_missing`), so a delisting cannot block a refresh. Only
  `^STOXX50E` is critical (`yahoo.CRITICAL_SYMBOLS`): a stock or `SX5T.Z` that Yahoo does not
  serve marks the source "degraded" in `scripts/refresh.py` and the rows already processed are
  kept (the basket freshness check, judged on its stalest ticker of `BASKET`, fails after 10 business days). The bar dated on the fetch day is excluded by the
  parser whatever the time of day (it is the live session until the European close and
  the official 3-month file covers it the next morning anyway). Archive folders and
  freshness use the UTC calendar date: a run between midnight and 01:00/02:00 Paris
  time is labelled with the previous day and also drops that day's completed bar until
  the next run (nothing wrong is written, one day arrives later).
- Conventions: local calendar date of the exchange time zone (as the backtest).
  Decimal policy (`yahoo.decimals_for`): index closes rounded to 2 decimals (published
  with two decimals; Yahoo carries float32 noise); stock closes not rounded (split-adjusted
  history is off the tick grid, no decimal count is published, and the backtest has always
  used the unrounded values), so the float64 Yahoo serves is stored and compared exactly.
  Yahoo follows the SIX calendar for `^STOXX50E`: a few Eurex sessions (2 Jan, 1 Aug,
  24 and 31 Dec, Ascension, Whit Monday) have no bar. The stocks carry bars on TARGET
  closing days (Euronext shut, mostly a repeated close): kept in the processed file,
  dropped and counted by `autocall.backtest.history.load_basket_history`.
- Archive: `data/raw/yahoo/<fetch date>/<name>.csv` (`STOXX50E`, `SX5T.Z`, `TTE.PA`,
  `MC.PA`, `SAN.PA`; columns date, timestamp, open, high, low, close, adj_close, volume)
  and `<name>_meta.json`. The legacy chart JSON files of the original snapshot
  (`data/raw/yahoo/STOXX50E.json`, `TTE.PA.json`, `MC.PA.json`, `SAN.PA.json`) are the
  fallback of `yahoo.latest_close_series` when a symbol has no CSV archive; they cannot be
  fetched again and exist on the original machine only. `autocall.backtest.history.build_sx5e_history`
  still reads `STOXX50E.json` (the raw splice the SX5E reproduction check compares with).
- Terms: Yahoo terms of use, personal/research use, no redistribution; unofficial
  endpoint with rate limiting.
- Health check: a one-month history downloads and its last completed session is within
  10 business days.

## Processed file `basket_closes.csv` (worst-of basket)

Written only by `autocall.data.build.build_basket_closes` (`fetch_data.py build --series
basket`, and the `build` step of `scripts/refresh.py`); read by the analyses only through
`autocall.backtest.history.read_processed_basket` / `load_basket_history` (backtest,
sensitivity, risk, app), and checked by the `health` step of `scripts/refresh.py` and by
`scripts/health_check.py` (key, row order, stalest ticker of `autocall.analysis.config.BASKET`, through
`store.read_series`; a ticker no longer in the basket keeps its rows, is named in the detail and is not judged).
Committed like the other processed files (private use; Yahoo terms: no redistribution, so a
public export strips it too).

| Column | Type | Content |
|---|---|---|
| `date` | ISO date `YYYY-MM-DD` | local trading date of the bar (Europe/Paris) |
| `ticker` | string | Yahoo symbol, one of `autocall.analysis.config.BASKET` |
| `close` | float | Yahoo daily close, split-adjusted, not dividend-adjusted, EUR, not rounded (shortest round-trip repr) |
| `source` | string | `yahoo` (CSV archive of `autocall.data.yahoo`) or `yahoo_chart_json` (legacy chart JSON fallback) |

Contract (`build.BASKET_CONTRACT`, the `basket_closes` entry of `store.CONTRACTS`, checked
again by the reader): UTF-8, header row, long
format, key (`date`, `ticker`) unique, sorted by key, close finite and > 0. Rows are the
bars as Yahoo publishes them, minus the live session of the fetch day and null or
non-positive closes; weekend or TARGET-closing-day bars are kept (the loaders drop and
count them, so `backtest.json: data.stocks.calendar_cleaning` reports the same counts as
before the file existed). The merge semantics are those of every processed file
(`store.merge_series`): new bars appended, revised values overwritten and counted, bars
absent from a refresh kept, a merge that would shrink the file refused, a second run with
the same archive writes nothing. A ticker with no archive (a failed fetch on a runner
without `data/raw/`, a renamed symbol) is "degraded": its rows already in `basket_closes.csv`
are kept as they are and the build reports it (`info["degraded"]`); when it has no row on disk
either, the build fails (`MissingRawData`) and nothing is written. A missing file or ticker makes
`load_basket_history` raise with the fetch/build commands; it never falls back to raw
files. Yahoo re-adjusts the whole history after a split or a spin-off; the contract names
`ticker` as its revision group, so `store.merge_series` treats a refresh that revises more
than `REVISION_SHARE_LIMIT` (5 %) and at least `REVISION_MIN_ROWS` (10) of a ticker's rows
on disk as a re-adjustment: accepted automatically (`auto_accept_group_replacement` of the
contract) only when the archive carries every date the ticker holds on disk, all of which are
then replaced (old- and new-basis closes never mix), otherwise `RevisionError` and nothing is
written. Every revision, small or whole, is
appended to `data/processed/build_checks.json` and reported by the informational
`quality vendor_revisions` check: inspect such a build by hand.

Equality with the legacy chart JSON (`build.legacy_basket_check`, printed by `fetch_data.py
build`): exact on common dates, no tolerance; `n_days_different` and `n_only_in_legacy`
must stay 0, `n_only_in_new` grows with every refresh.

## ECB Data Portal (SDMX 2.1 REST)

- Base `https://data-api.ecb.europa.eu/service/data/`, `format=csvdata`, `detail=dataonly`
  for pulls, `startPeriod=YYYY-MM-DD` for incremental pulls (the loader re-pulls 30
  calendar days before the last processed date to pick up revisions);
  `updatedAfter=<ISO datetime>` also works (adds an `ACTION` column). Use HTTP/1.1 and
  a browser User-Agent.
- Archive (`data/raw/ecb/<YYYYMMDD>/`): a full-history pull is stored as `yc_aaa.csv`,
  `yc_all.csv`, `estr.csv`; an incremental pull as `<stem>_since<YYYYMMDD>.csv` (window start
  in the name, e.g. `yc_aaa_since20260923.csv`), so it never replaces a full-history file
  pulled the same UTC day; a failed answer is kept as `<name>.failed`.
  `autocall.data.ecb.read_archived` combines the most recent full-history pull with every
  incremental pull fetched after it, in manifest `fetched_at` order (00:00 UTC of the folder
  date when unknown; not the folder date, which `--as-of` can set earlier than the fetch); a
  later pull wins on a common key (ECB revisions). Without any full-history pull, every
  incremental pull is combined. `fetch --source ecb --full` re-pulls the full history.
- Yield curves: `YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_<tenor>` (AAA issuers) and
  `G_N_C` (all issuers), tenors 3M, 6M, 1Y to 10Y, 15Y, 20Y, 30Y; the `+` operator
  pulls every tenor of a curve in one request (2 requests per refresh, 8.3 MB each for
  the full history: 15 tenors x 5,659 days from 2004-09-06). All 30 keys answered 200
  on 2026-10-26; last observation 2026-10-23 (AAA 5Y 3.1104 %, 10Y 3.3694 %;
  all-issuers 9Y 4.0026 %).
- Compounding: the series title (`TITLE_COMPL`) reads "Svensson model - continuous
  compounding" and the technical notes state "The continuous method is used to compound
  interest rates"; rates are percent per annum (`UNIT` PCPA). The loader therefore only
  divides by 100: `zero_rate` is a continuously compounded decimal, `DF = exp(-r T)`
  (`docs/design.md` states the same convention). The health check fails if the title stops
  saying "continuous compounding"; it does not read `UNIT`: a switch of `OBS_VALUE` from
  percent to decimals is refused at the merge by the unit check (section "Operations").
- EUSTR: `EST/B.EU000A2X2A25.WT` (volume-weighted trimmed mean), 1,810 observations
  2019-10-01 to 2026-10-23 (2.442 % on 2026-10-23); stored as a decimal, it is a simple
  annualised overnight rate (ACT/360), not a zero rate.
- Not used but checked: EONIA `EON/D.EONIA_TO.RATE` (1999-01-04 to
  2021-12-31, frozen; EONIA = EUSTR + 8.5 bp from 2019-10-02), Bundesbank BBSIS daily
  Svensson Bund curve (1997-08-07+, 2 decimals, same-day publication) as a pre-2004
  backfill, ECB `FM` monthly Euro Stoxx 50 average (no daily series exists at the ECB).
- TLS: the uv-managed Python's default CA bundle (`/private/etc/ssl/cert.pem`) lacks the
  Sectigo root of `data-api.ecb.europa.eu`; `autocall.data.http` verifies every request
  against certifi's bundle only, with no fallback to the system store: a missing `certifi`
  raises an ImportError naming `uv sync` before any request (a failed source for the fetch and
  health steps, never a number). `certifi` is a declared dependency in `pyproject.toml` (it no
  longer relies on arriving through yfinance).
- Terms: ECB statistics usage policy, free reuse including commercial with the mention
  "Source: ECB statistics"; statistics must not be modified (a unit conversion is not a
  modification of the statistic, but say so where numbers are shown).

## Calibrated market records (`market_<YYYYMMDD>.json`)

Not a source: derived data, written by `scripts/calibrate_market.py` from the archived Eurex
chains, and listed here because every analysis of a past date reads it.

- Two kinds, same file name `data/processed/market_<YYYYMMDD>.json`. Full snapshot: the published
  valuation date (the one `market_latest.json` names), with its filtered quotes (`quotes`), about
  218 KB. Compact record: every other archived date, the same snapshot without `quotes`, with
  `"record_kind": "compact"` and a `calibration` block (spot source, fit quality, arbitrage flag),
  written without indentation, about 12 KB. A date calibrated before compact records existed keeps
  its full snapshot (2026-10-22); a full snapshot is never replaced by a compact one.
- Schema: `autocall.market.snapshot.COMPACT_KEYS` and `CALIBRATION_KEYS`, checked on load. The CSV
  contracts of `autocall.data.store.CONTRACTS`, which the health checks iterate over, do not
  describe these JSON records.
- Readers: `load_market` and `autocall.market.snapshot.load_record` read both kinds; a compact
  record rebuilds the surface and the local vol exactly, but `quotes` is None, so a vol bump or a
  sticky-strike bump (a refit on the quotes) and the analyses that read the quotes need the full
  snapshot of the published date (`docs/design.md`, `autocall.market`).
- Commands: `uv run python scripts/calibrate_market.py --all-missing --until <valuation date>`
  (compact records for the archived dates without one, oldest first; the pointer,
  `calibration.json` and the figures untouched); `--recalibrate-archived` rewrites the compact
  records after a change of the calibration settings; a corrupt record of an older date is
  repaired with `--date D --until <valuation date>`. The refresh's calibrate step runs the first
  one (`ops/README.md`, section 11).
- Spot: the official SX5E close when the Eurex header is 0.0 (most past dates), so a compact record
  carries STOXX-derived data: the public-export rule below applies to it as to a full snapshot.

## Public term sheets (`data/reference/public_terms.json`)

The benchmark (`autocall.analysis.benchmark`, `scripts/run_benchmark_terms.py`) prices issued
autocallables on the market record of their own pricing date. Its only external facts are the
hand-entered entries of `data/reference/public_terms.json`, one per public document: the url, the
date it was read (`retrieved_on`), the sha256 of the document bytes and `sha256_source` (which
fetch the hash belongs to), the terms mapped onto `AutocallSpec`, the terms as printed, the
features the payoff cannot express, and the disclosed values (`REQUIRED_FIELDS` in the module).

- Read online, hashed, not kept. The documents (SEC filings in HTML, issuer final terms in PDF)
  are read from their url and only their hash and the extracted terms are recorded. No copy is
  kept in the repository; whether to archive them under `data/raw/reference/` (git-ignored, like
  every raw file) is a decision I have not taken (`conventions.local_copy` in the file). Without a
  copy, a document that its issuer moves or deletes can no longer be re-read, and the hash only
  proves what was read if the bytes are found again.
- SEC EDGAR (`www.sec.gov/Archives/edgar/...`): sec.gov refuses an automated client that does not
  declare a contact in its User-Agent (HTTP 403 "Undeclared Automated Tool", received with `curl`
  on 2026-10-27). For the four SEC entries `sha256_source` therefore names a copy downloaded on
  2026-10-26 (bytes not kept), not the `curl` of the next day.
  Sending a declared User-Agent (a name and an e-mail address, the form the SEC asks of automated
  tools) would let the hashes be re-checked; I have not sent one, because it means giving a
  personal e-mail address to the SEC. Nothing in the refresh fetches these documents.
- Issuer pages (the Deutsche Bank and CIC PDFs) answered a plain fetch on 2026-10-27, and the bytes
  matched the copy of 2026-10-26.
- An entry that cannot be read is `not_retrieved` and nothing from it is used; a gap between the
  model and an issuer's disclosed value is a finding, never a calibration target.

## PRIIPs regulatory text

`autocall.analysis.priips` computes an estimate of PRIIPs type, not a regulatory KID (`LABEL`). The
text it follows is Commission Delegated Regulation (EU) 2017/653 (the PRIIPs RTS), as amended by
Delegated Regulation (EU) 2021/2268.

- EU text: not retrievable automatically. EUR-Lex returned empty pages to a read-only fetch of its
  ELI, CELEX HTML and Official Journal PDF URLs on 2026-10-27 (`EU_2017_653_ELI`,
  `EU_2021_2268_ELI` in the module).
- UK onshored copy: read instead, on 2026-10-27, in the FCA Handbook (Annex II, Annex VI; URLs in
  `RTS_REFERENCE` and the `FCA_*_URL` constants). Every implemented formula cites its point of that
  copy. Whether the EU text differs at the points used is not verified; reading the EU text by hand
  is the open check.
- In the UK copy Annex IV (performance scenarios) is deleted, so neither available source gives the
  scenario methodology: the scenarios are not implemented (`SCENARIOS_NOT_IMPLEMENTED`).
- Credit risk: the credit quality step is an input assumption of the run (no ECAI assessment
  exists for a hypothetical issuer); the step-to-measure tables are those of Annex II Part 2 of the
  UK copy.

## Paid replacements when a free endpoint breaks

| Vendor | What | History | Price (as recorded) | Access | Notes |
|---|---|---|---|---|---|
| Databento, dataset `XEUR.EOBI` | Eurex statistics schema: official settlement price (final/preliminary, actual/theoretical flags), open interest, cleared volume, OHLCV-1d, definitions; OESX listed with 8,250 instruments | since 2025-03-10 | Standard USD 199/month (Eurex included), usage-based from USD 5/GB, Plus USD 1,750/month, Unlimited USD 4,500/month; USD 125 free credit on sign-up | REST + `databento-python`, API key | documented, versioned API; the natural replacement for the website endpoint and a backfill to 2025-03; redistribution only on Plus/Unlimited |
| Deutsche Boerse Marketplace, "Option Prices and Greeks" (Canari.dev) | 5-minute sampled bid/ask, fitted fair value, implied vol, Greeks, forward for all Eurex options (about 240 underlyings incl. EURO STOXX 50); zipped daily files; live delayed API | since April 2019 | not published (quote; a search snippet shows USD 19,300/year on AWS Marketplace, unverified) | OAuth2 client-credentials API (`marketplace.deutsche-boerse.com/api/v1`), samples from analytics@deutsche-boerse.com | model-fitted intraday quotes, not official settlements |
| OptionMetrics IvyDB Europe (WRDS product `optionm_europe`) | daily settlement prices, implied vols, Greeks, constant-maturity surfaces; EURO STOXX 50 index options confirmed from January 2002 (JFM 2024 paper, Eurex settlement prices) | since 2002-01 | unpublished; academic access through a school WRDS subscription | WRDS SQL/Python after institutional login | internal research use only; a personal 10-year automated toolkit is probably outside the licence |
| STOXX historical-data licence | full-history `h_sx5e.txt`, `h_sx5t.txt`, `h_v2tx.txt` and corporate-action files over HTTP Basic auth or SFTP `data.stoxx.com` | 1986-12-31+ | unpublished | STOXX sales | the only fully compliant route for SX5T and post-2016 SX5E |

Dead ends (no point retrying without new information): Deutsche
Boerse Public Dataset on AWS (deprecated, 403), Eurex Market Statistics Offline (20-day
retention by design), Yahoo volatility tickers (none exist), Stooq (bot check), FRED (no
STOXX series), EODHD and Twelve Data (index coverage unverified behind registration),
Cboe DataShop (no Eurex products), Oxford-Man realized library (host gone).

## Project policy

1. Raw files (`data/raw/`) are never committed or redistributed: Eurex website data,
   STOXX Restricted Data, Yahoo personal-use data. Manifests record provenance so a
   file can be re-fetched or its licence status reviewed.
2. Processed series (`data/processed/*.csv`) are committed for private, non-commercial
   use of this project only. The ECB series are freely reusable with the attribution
   "Source: ECB statistics".
3. A "public export" (publishing the repository, sharing the Streamlit app with data,
   handing the toolkit to a third party) must strip every STOXX-derived series:
   `sx5e_history.csv` (rows with source `stoxx_file` and `stoxx_3m`; the Yahoo rows are
   under Yahoo's own no-redistribution terms), `sx5t_history.csv`,
   `vstoxx_term_structure.csv`, `sx5e_dividend_points.csv`, `sx5e_history_checks.json`,
   and the Eurex-derived `fexd_settlements.csv`, `fesx_settlements.csv` and `market_*.json`
   records (full snapshots and compact records alike: both carry the official close as spot).
   What remains shareable is code, ECB series, the hashes and extracted terms of
   `data/reference/public_terms.json` (public documents), and metrics that quote no raw price.
4. No number is ever fabricated: a source that fails leaves the processed file as it was,
   `fetch_data.py` exits 1, and the health report names the source.

## Operations

```
uv run python scripts/fetch_data.py fetch            # all sources (Eurex: every offered date not yet archived)
uv run python scripts/fetch_data.py fetch --source eurex --as-of 20261023
uv run python scripts/fetch_data.py build            # merge archives into data/processed/*.csv
uv run python scripts/fetch_data.py fetch --source yahoo && uv run python scripts/fetch_data.py build --series basket   # worst-of basket only
uv run python scripts/fetch_data.py health           # exit 1 when any source fails
uv run pytest tests/test_data.py --run-network       # live tests (skipped by default)
```

- Schedule: weekly is enough for Eurex (21-day window) and the STOXX 3-month files (the
  pull must run at least every ten weeks); ECB and Yahoo are incremental by nature.
  Running daily costs about 30 Eurex requests per business date plus 17 small files.
- Raw archive (`store.write_raw`): a file archived under
  `data/raw/<source>/<YYYYMMDD>/` is never overwritten with other bytes. A re-download that
  differs keeps the file and its manifest entry (`fetch` prints "kept as archived"; the entry
  returned carries `kept_original` and the sha256 not written), as does a file found there
  without a manifest entry. One exception: a STOXX, Yahoo or ECB file re-fetched the same UTC
  day as its recorded `fetched_at` replaces that day's snapshot (a second run of the day picks up
  a same-day update); `--as-of` relabelling an older folder therefore writes only the files it
  does not hold yet. Eurex business-date folders admit no exception (section "Eurex").
- Freshness of the processed files (`autocall.data.health.series_last_date`, the `series` rows of
  `scripts/health_check.py` and the `health` step of `scripts/refresh.py`): a file is as old as its stalest series, each VSTOXX column (V2TX, V6I1 to V6I8),
  each ECB curve and each basket ticker of `BASKET` (the other files: their last date), so a
  sub-index or a curve no longer published fails after 10 business days although the other
  series go on (the detail names it). When every series ends on the same date the detail is the
  file's last date, as before.
- Idempotent: a second run on the same day writes nothing ("unchanged" per file,
  "no change" per series). Changed historical values go through the revision guard of
  `store.merge_series`: more than `REVISION_SHARE_LIMIT` (5 %) and at least
  `REVISION_MIN_ROWS` (10) revised rows of a revision group (the whole file for a STOXX, ECB
  or Eurex file) are merged only once accepted: automatically for a basket stock, by a human
  for every other file after comparing the new raw archive with the processed file
  (`uv run python scripts/fetch_data.py build --accept-revision <file name>`; the entry is
  logged with `accepted`); a ticker or the Yahoo rows of an index history only as a
  whole-group replacement carrying every date on disk (a whole file is merged as the refresh
  carries it); otherwise `RevisionError` and nothing is written. A value outside
  the plausibility bounds of its contract (`store.CONTRACTS`: VSTOXX 3 to 200 vol points, ECB
  zero rates and ESTR -5 % to 20 % as decimals, SX5T 100 to 1e6, dividend points 0 to 20,000,
  FEXD settlements 0 to 1,000, FESX settlements 1,000 to 30,000; set on 2026-10-26
  around the printed ranges, e.g. VSTOXX 9.5 to 120.8) raises `PlausibilityError` and nothing is written; only the rows a merge would write
  are checked. The bounds catch both a x100 and a /100 unit change only where high < 100 x low
  (VSTOXX, FESX): a /100 ECB rate, FEXD settlement, dividend point or SX5T close above 10,000 (15,096 on 2026-10-23)
  stays inside them, hence the unit check below. Every revision of a revision group (a basket
  ticker, the Yahoo rows of an index history) and every accepted wholesale revision is logged to
  `build_checks.json` before the CSV is written; an ordinary correction of a STOXX, ECB or Eurex
  file (below both limits) is applied without a log entry.
  Official STOXX 3-month closes already in `sx5e_history.csv` / `sx5t_history.csv` are kept
  over Yahoo once their date leaves the rolling window (`build.keep_official_rows`; count
  `stoxx_3m_rows_kept_from_processed_file`, in `sx5e_history_checks.json` for SX5E and in the
  checks `build_sx5t_history` returns for SX5T). Rows absent from
  a refresh are kept; a merge that would shrink a file raises.
- Unit check (`store.check_units`, columns and floors in `Contract.unit_floors`: ECB curve and
  ESTR, FEXD settlements, dividend points, SX5T and SX5E closes): a refresh whose values are about 100 times or 1/100 of those on disk raises
  `UnitChangeError` (a `PlausibilityError`): nothing is written, the build of that series fails
  with the file and the factor named, `fetch_data.py build` exits 1 and the refresh stops at its
  build step, as for the bounds. `--accept-revision` never waives it: a unit change is fixed in
  the loader (`autocall.data.ecb` divides `OBS_VALUE` by 100), then the archives rebuild. It
  closes the gap of the incremental ECB pull: a switch of `OBS_VALUE` from percent to decimals
  rescales only the 30-day overlap and the new dates, which the revision guard sees as an
  ordinary correction (1.3 % of the ESTR rows, 0.4 % of the curve rows) and the bounds admit.
  Two row sets per column, each split into the series of `Contract.unit_series` (one ECB curve,
  one FEXD maturity; the whole column for the other files; since 2026-10-30), and
  refused when, for one series, the median of |new / reference| over its rows whose |reference|
  exceeds the floor lies above `UNIT_RATIO_LIMIT` (30) or below 1/30 (the message names the
  series refused and how many were judged):
  - revised rows (keys on disk whose value changes beyond 1e-9), against their value on disk;
  - appended keys, against the last value on disk of the same key without its date (curve and
    tenor; FEXD maturity; the whole column otherwise); a FEXD maturity just listed has none and
    is not compared.
  Floors, at or below which a reference is not compared (a ratio there is noise, not a unit): rates
  0.001 (0.1 %), FEXD settlements and index closes 1 point, cumulated dividend points 100 points
  (passed on 2016-07-05; near the 2015-12-18 base a one-year ratio reaches 46).
  Replay on the processed history (2026-10-29, scripts kept out of the repository; the processed
  ECB files equal what the archived full pulls of 2026-10-26 rebuild): each date's next 1 and 5
  dates, and 21, 63 and 252 dates on every fifth date, appended to the history before it with the
  30-day overlap unchanged; an ordinary -1 bp correction of the overlap every week of 2020-2021;
  full-history merges onto the ECB files cut at eight dates of 2014-2022. No refusal; median ratio
  within 0.146 to 4.42 for ESTR (low: the July 2022 hike from -0.58 %), 0.467 to 4.22 for the
  curve and 0.83 to 5.97 for the cut files (one median per curve, replay of 2026-10-30), 1.0 to
  1.82 for dividend points, 0.64 to 2.60 for SX5E and SX5T, 0.978 to 1.013 for FEXD (one median
  per maturity, 20 dates only): a factor of 4 or more from the limits, which
  are a factor of 3.3 from a x100 or /100 change. Not detected: a set with no reference above the
  floor (ESTR at -0.09 % from 2022-07-27 to 2022-09-13, 1.9 % of its dates; the curve was never
  entirely within +-0.1 % from 2004 to 2026); a rescaling by less than 30; one tenor rescaled
  among the tenors of its curve (the tenors are pooled: one median per tenor refused three real
  merges of the replay, the all-issuer 5y on 2020-03-26 at 0.031 and the AAA 10y from 2016-09-08
  at 0.017 and 0.021, rates reaching zero from just above the floor in absolute value, e.g. 0.123 %
  to -0.004 %; a curve is one SDMX
  request, so a unit change of the source moves the whole curve); a unit change
  merged before this check (its correction back would be refused). Possible false refusal, never
  met in the history: a single series landing within 1/30 of its last value from above the floor
  in one step (ESTR from 0.40 % to 0.01 %), or a lone revised print corrected to within 1/30 of
  its value on disk; the build then fails with the factor named at every refresh (the reference
  on disk does not move) until a human reviews.
  The basket has no unit check (a stock split is a legitimate rescaling, handled by the
  whole-ticker replacement).
- Calendar: index series keep one row per TARGET trading day (rules of
  `autocall.backtest.history`); VSTOXX and dividend points lose weekends and TARGET
  closing days (the STOXX files repeat the previous print on Good Friday 2005 and on
  1 May); ECB and FEXD rows are kept as published (both sources publish on TARGET
  business days only, verified on the processed files).
- Reproduction check: `sx5e_history_checks.json` compares the composed series with the
  raw-file splice `autocall.backtest.history.build_sx5e_history()` (frozen file + legacy
  Yahoo JSON, which stops at 2026-10-23), not with `load_sx5e_history()`, which reads the
  processed file back once it exists. `n_days_different` and `n_only_in_legacy` must stay
  0; `n_only_in_new` grows with every refresh.
- Known gaps: SX5T 2015-12-18 to 2026-07-23 (the backtest's gross-return series bridges it with
  SX5E plus the daily STOXX dividend points, `load_sx5e_gross_return_history`); dividend points
  before 2015-12-18; option and dividend-futures settlements before 2026-09-28, index-futures
  settlements before 2026-09-29; V6I1/V6I3 missing days.
- Bare checkout (no `data/raw/`): every analysis input is in `data/processed/`, except
  the splice validation of `scripts/run_backtest.py` (frozen `hbrbcpe.txt` and a Yahoo
  `^STOXX50E` archive, both written by `fetch`) and the raw Eurex chains read by
  `scripts/run_validation.py`; `ops/README.md` lists what runs where.

## Verification log, 2026-10-26

- STOXX: 12 files HTTP 200 (`text/plain`), sizes and first/last rows as in the table
  above; second fetch of the day: 11 unchanged, V6I1 rewritten after the parser fix.
- Eurex: OESX overview 200 (6,894 B, 21 trading dates, 28 monthly expiries 20261120 to
  20351221, 7 weekly, 3 end-of-month); detail 20261218 for 20261022: 200, 51,631 B,
  170 calls and 170 puts; FEXD overview 20261023: 200, 2,822 B, 14 rows; FEXD detail:
  empty header; busdate 20260925 and 20260901 and the Saturday 20261025: 200 with an
  empty header (580 B).
- ECB: AAA 5Y 200 (title "continuous compounding"); AAA and all-issuers 15-tenor `+`
  requests 200 (31 lines for 2 observations); EST 200; `startPeriod` and `updatedAfter`
  both 200. First urllib attempt failed with `CERTIFICATE_VERIFY_FAILED` until certifi's
  bundle was used.
- Yahoo: yfinance 1.7.0, `^STOXX50E` 4,907 bars in 0.4 s, `SX5T.Z` 7,392 bars in 0.4 s.
- Processed (first build): `sx5e_history.csv` 10,136 rows 1986-12-31 to 2026-10-23,
  identical to the raw splice `autocall.backtest.history.build_sx5e_history()` on all
  10,136 days (max abs difference 0.0, no day on one side only); `sx5t_history.csv`
  7,393 rows; `ecb_yield_curve.csv` 169,770 rows 2004-09-06 to 2026-10-23 (15 tenors on
  every one of 5,659 dates per curve, no duplicate key, no weekend row); `ecb_estr.csv`
  1,810 rows.
- Second pass, 13:21 UTC: `health` ok for the four sources (latencies 0.26 to
  1.60 s, every last date 2026-10-23); `fetch` of every source: Eurex 2 probes of
  2026-09-25 (still empty), 12 STOXX files unchanged (same sha256), 2 Yahoo CSVs
  rewritten (the live bar of 26 Oct moved from 6110.30 to 6110.75), ECB incremental
  pull from 2026-09-23 (31,981 / 31,991 / 1,387 bytes); `build` twice: no change for
  every series. `vstoxx_term_structure.csv` rebuilt from the archive without the Good
  Friday 2005 row: 7,079 rows; `sx5e_dividend_points.csv` rebuilt without the eight
  1 May rows: 2,778 rows 2015-12-18 to 2026-10-26. `hbrbcpe.txt` still answers HTTP 200
  at its URL (HEAD, text/plain); the local copy is 688,500 B, 7,677 lines.
- Worst-of basket, 2026-10-26 14:14 UTC: one yfinance fetch of `TTE.PA`, `MC.PA`, `SAN.PA`,
  6,890 bars each (2000-01-03 to the live bar of 2026-10-26), archived under
  `data/raw/yahoo/20261026/` (the six new manifest entries added, the four existing ones
  unchanged). After the live-session guard: 6,889 bars per ticker, the same 6,889 dates
  as the legacy chart JSON and the same float64 values on every one (max absolute
  difference 0.0, no date on one side only). `build --series basket`: 20,667 rows
  2000-01-03 to 2026-10-23; second run: no change. `load_basket_history` on the processed
  file and on the legacy JSON: identical frames and calendar counts.
