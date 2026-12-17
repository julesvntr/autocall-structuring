# Design and conventions

Interfaces between the modules and the conventions they share. The equations
behind each method are in `docs/methodology.md`; source facts and licences in
`docs/data_sources.md`; operations in `ops/README.md`.

## Ground rules

- Every number that appears in the README, the note or the app text is
  written by a script into `results/metrics/<section>.json` via
  `autocall.results.save_metrics`. Nothing is quoted that was not measured.
- No valuation date and no spot level is written in code or prose as a constant of the model: the
  valuation date, the spot and every market input come from the processed snapshot the run loads
  (`data/processed/market_latest.json` names the published one). A date that is a fact of the
  project's history (when an archive started, when a file froze, a frozen test fixture) is named as
  such.
- Assumptions (not market data) are named as such in code docstrings and in metrics
  (key `assumptions`).
- `src/autocall/product.py` owns the payoff. Do not re-implement the payoff elsewhere
  except as a vectorised variant that is tested for equality against it (the PDE's
  `autocall.pde.apply_observation`, the torch twin `autocall.surrogate.payoff.cashflow_components`).
- Seeds are explicit. Random numbers depend on `(seed, n_paths, batch_size)` and on nothing else:
  same triple = same paths (common random numbers for finite-difference Greeks, variants and paired
  differences). The thread count (`workers`, `AUTOCALL_MC_WORKERS`) is outside that contract: any
  thread count gives the same paths bit for bit.
- Raw third-party data lives in `data/raw/` (git-ignored). Derived, committed data
  lives in `data/processed/`; hand-entered reference facts with their provenance in `data/reference/`.
- Units: prices and cash flows per unit of notional (0.98 = 98%). Rates continuously
  compounded unless stated. Time in years, ACT/365 from the valuation date.
- Libraries available: numpy, scipy, pandas, matplotlib, torch (MPS available), streamlit,
  pytest, plus yfinance and certifi for the data layer (`pyproject.toml`; on Linux torch
  comes from the PyTorch CPU index). No new dependencies without updating `pyproject.toml`
  and `uv.lock` together.
- Figures: matplotlib with the SciencePlots `science` style, without LaTeX, and one palette
  (`autocall.plotting`), saved as PNG at 300 dpi to `results/figures/` via `autocall.plotting.save`.
  Labelled axes with units, no title that restates the axis labels, labels on the curves where
  they fit.

## Market data snapshot (one per valuation date)

- `data/raw/eurex/<YYYYMMDD>/oesx_<YYYYMMDD>.json`: Eurex public statistics API, product OESX
  (EURO STOXX 50 index options), one folder per business date, one file per monthly expiry listed
  on that date (the second date in the name is the expiry). Fields per row: `callOrPut`,
  `strike`, `dSettle` (daily settlement price, index points), `openInterest`, `volume`.
  Top-level keys `dataRowsCall`, `dataRowsPut`. The folder's `overview.json` header holds
  `underlyingClosingPrice`, filled for the latest business date only (0.0 on most past dates):
  the spot of a snapshot is the header value when positive, else the official close of the
  valuation date in `data/processed/sx5e_history.csv` (`autocall.market.eurex.official_close`;
  `EurexData.spot_source` records which).
- Put-call parity regression of C - P on K per expiry gives DF(T) and F(T); the fits are stored
  in the snapshot (`MarketSnapshot.parity`). Implied dividend yields show the April-May dividend
  season.
- `data/raw/stoxx/hbrbcpe.txt`: official STOXX file, price indices in EUR, daily,
  1986-12-31 to 2016-10-04 (frozen at the source), `;`-separated, dates `dd.mm.yyyy`, column `SX5E`.
- `data/raw/yahoo/STOXX50E.json`: legacy Yahoo chart API archive, ^STOXX50E daily close from
  2007-03-30 (overlaps the STOXX file over 2007-2016); the living series is
  `data/processed/sx5e_history.csv` (section "Living data").
- Worst-of basket: TotalEnergies, LVMH, Sanofi (`autocall.analysis.config.BASKET`), daily close
  (split-adjusted, not dividend-adjusted) since 2000-01-03, in `data/processed/basket_closes.csv`.

## Reference product (base case)

`AutocallSpec()` defaults (`autocall.analysis.config.BASE_SPEC`): 5 years, annual observations,
autocall trigger 100% from year 1, conditional coupon with memory paid if the index is at or
above 80% of its initial level (coupon barrier: a design choice of the reference product, since a
conditional memory coupon needs a level), European protection barrier 60% observed at maturity
only. Struck at the close of the valuation date (the snapshot's spot). The coupon is solved so
that the note's model value is `autocall.analysis.config.TARGET_PRICE` (98% of notional: the note
is issued at par, the 2% difference is the issuer margin including distribution), then rounded
down to the quote grid (`autocall.analysis.pricing.QUOTE_STEP_BP`). Discounting on the
parity-implied curve; issuer funding spread 0 in the base case and shown as a sensitivity.

## Module interfaces

### `autocall.product`
- `AutocallSpec` (dataclass: `maturity_years`, `obs_per_year`, `autocall_trigger`,
  `trigger_step_down`, `first_call_obs`, `coupon_rate`, `coupon_barrier`, `memory`,
  `protection_barrier`; `obs_times()`, `n_obs` (a property), `triggers()`, `with_()`).
- `cashflow_components(perf, spec) -> CashflowComponents` (per-path redemption `R` and coupon units
  `U` by observation; price = A + c K, `docs/methodology.md` section 1), `mc_estimate(values,
  antithetic)` (mean and standard error on the antithetic pair means), `decompose_price`,
  `solve_coupon`, `lifetime_stats`, `worst_of`.

### `autocall.market`
- `MarketSnapshot` with `valuation_date`, `spot`, `df(T)`, `fwd(T)` (vectorised),
  `surface` (implied vol surface with `implied_vol(k, T)`, `total_variance(k, T)` where
  `k = log(K / F(T))`), `local_vol(k, t) -> sigma` (vectorised in k, scalar t), `quotes` (the
  filtered implied-vol quotes; None for a compact record), `is_compact` (a property), `fingerprint()` and
  `bumped(vol_shift=0.0, rate_shift=0.0, div_shift=0.0, sticky="moneyness") -> MarketSnapshot`
  (`autocall.market.snapshot.MarketSnapshot.bumped`): rate shift d = `DF * exp(-d T)` and
  `F * exp(+d T)`; dividend shift d = `F * exp(-d T)`; vol shift = parallel shift of the quoted
  implied vols, then a refit from the current surface with the ridge `BUMP_SHAPE_ANCHOR` on the
  shape parameters. `sticky="moneyness"`: under a rate or dividend shift the surface is kept in k
  (the smile moves with the forward). `sticky="strike"`: the quotes keep their strikes and implied
  vols, their k moves with the new forward and the surface is refitted. A refit that does not
  converge raises. A compact record (no quotes) refuses what needs the quotes: a vol shift, or a
  sticky-strike shift that moves the forward (ValueError naming the full snapshot).
- `load_market(valuation_date=None) -> MarketSnapshot` reads
  `data/processed/market_<YYYYMMDD>.json` of the given date or, when none is given, of the date
  named by `data/processed/market_latest.json` (then the newest processed file, then the newest raw
  Eurex folder: `resolve_market_date`). A processed file is read whichever its kind: the full
  snapshot of a published date, or the compact record of an archived date (quotes None). Only when
  the processed file is missing does it recalibrate from the raw Eurex files of that date (not
  saved); it raises when both are missing. `autocall.market.snapshot.load_record(date)` reads a
  processed record and never recalibrates (the readers of the market history, the in-life view and
  the benchmark use it).
- Compact archived records: `autocall.market.snapshot.write_compact_record` writes the snapshot of
  an archived date without its `quotes` block, same file name, `"record_kind": "compact"`, no
  indentation, plus a `calibration` block (spot source, fit quality, arbitrage flag). Schema
  `autocall.market.snapshot.COMPACT_KEYS` / `CALIBRATION_KEYS`, checked on load; the surface and the
  local vol are rebuilt exactly (they depend on the curves, the surface parameters and the
  local-vol settings only). A full snapshot is never replaced by a compact one. `fingerprint()`
  hashes `FINGERPRINT_KEYS` (valuation date, spot, curves, surface, local-vol settings): the key of
  the incremental market history and in-life view.
- `autocall.market.dividends` (FEXD dividend futures, STOXX dividend points):
  `fexd_on(valuation_date)` and `dividend_points_until(valuation_date)` (rows dated after the
  valuation date dropped), `build_schedule(valuation_date, spot, fexd, points) -> DividendSchedule`
  (discrete flows on ex-dates, `q_div(T)`, `bumped`), `HistoricalSeason`, `quarterly_reading` (the
  March, June and September contracts read as year to date), `implied_repo`, `seasonal_forward`,
  `dividend_bumped_market`, `decrement_market` (a decrement index on the SX5E surface),
  `fesx_minus_parity` (FESX settlements against the parity forwards). The seasonal forward is an
  analysis option of `scripts/run_dividends.py`, not the default and not persisted: `to_dict` and
  `fingerprint()` see the pillars only, so a market with the seasonal forward has the fingerprint of
  its log-linear market. No fingerprint-keyed reader (market history, in-life view) uses it today;
  one that did would have to add it to its cache key.
- `autocall.market.heston`: `HestonParams` (kappa, theta, xi, rho, v0; the property `feller_ratio`),
  `heston_cf` (little-trap form), `put_prices` / `otm_prices` / `call_prices` / `implied_vols`
  (COS expansion, `N_COS` terms, range `L_COS` from the cumulants), `calibrate_heston(quotes) ->
  HestonCalibration` (vega-weighted on the quotes between `T_MIN_CALIBRATION` and
  `T_MAX_CALIBRATION`, multistart `default_starts`). Used by the model-risk study and by the jump
  models below: the pricer does not accept Heston.
- `autocall.market.jumps` (Merton and Bates, in the setting of `autocall.market.heston`: dynamics on
  the forward, undiscounted prices per unit of forward at k = ln(K / F)): `MertonParams` (sigma, lam
  jumps per year, log jump sizes N(mu_j, sigma_j^2)), `BatesParams` (a `HestonParams` plus lam, mu_j,
  sigma_j), `jump_compensator`, the characteristic functions `merton_cf` and `bates_cf` (the Black or
  the Heston one times `jump_cf_factor`), a COS pricer for any characteristic function
  (`cos_put_prices`, `cos_otm_prices`, `cos_implied_vols`, with the term count and the truncation
  width of the Heston pricer; `merton_*` and `bates_*` variants) and `merton_put_series`, the
  Poisson-weighted sum of Black prices that checks the expansion without a Fourier inversion.
  What it fits, on which data: `calibrate_merton(quotes)` and `calibrate_bates(quotes)` fit the
  filtered Eurex quotes of a snapshot (`MarketSnapshot.quotes`) with the quote selection, the
  residual and the optimiser of `calibrate_heston` (out-of-the-money quotes of the same expiry
  window, model minus market price over the Black-76 vega, bounded least squares from the fixed
  starts `default_merton_starts` / `default_bates_starts`, `MAX_NFEV` evaluations per start, the
  start with the lowest objective kept whether or not it converged: `success`, `starts`);
  `flat_vol_fit` is the same fit with one constant volatility, the reference of the other fits. The
  bounds (`MERTON_LOWER` / `MERTON_UPPER`, `BATES_LOWER` / `BATES_UPPER`) are assumptions, not data:
  a fitted parameter within `BOUND_TOLERANCE` of one is listed in `at_bounds` and is set by the
  bound, not by the quotes (the jump block of a Bates fit is weakly identified on these expiries;
  each calibration records a `pricing_check` of its optimum). `model_implied_vols` and
  `bucket_rmse`: implied-vol errors of a model overall, by log-moneyness bucket (`MONEYNESS_EDGES`,
  `MONEYNESS_BUCKETS`) and by expiry. Used by the teacher anchors only
  (`scripts/run_teacher_anchors.py`): the pricer accepts neither model.

### `autocall.mc.engine`
- `simulate_local_vol(local_vol, fwd, spot, obs_times, n_paths, steps_per_year=52,
  seed=0, antithetic=True, y0=1.0, batch_size=DEFAULT_BATCH_SIZE, workers=None) -> perf (n_paths, n_obs)`.
  State `Y = S / F(t)` is a martingale; local vol is evaluated at `k = log Y`.
  `perf = Y * F(t_i) / spot`, so a spot bump `y0 = 1 + h` keeps the strike at the original
  fixing (sticky-strike delta). `steps_per_year=52` is only the function's default; the
  project reference grid is `autocall.analysis.config.REFERENCE_MC` (antithetic paths on a daily
  grid with a fixed seed), the default `mc` of `autocall.analysis.pricer`, which passes its
  `steps_per_year` to the engine; a result on another grid says so. Every observation date is a
  grid point (`build_time_grid`).
- Random numbers: one `SeedSequence(seed).spawn` stream per batch of `batch_size` paths, drawn in
  time order, so a longer simulation extends a shorter one bit for bit. `workers` threads advance
  the batches (`resolve_workers`: the argument, else `AUTOCALL_MC_WORKERS`, an empty value counting
  as unset, else `min(DEFAULT_MAX_WORKERS, cpus)`); the paths do not depend on it. `local_vol` must be
  thread-safe (`LocalVolTable` is: a race on its row cache only recomputes a row). Threads only, no
  process pool.
- `simulate_black_scholes(sigma, fwd, spot, obs_times, n_paths, seed, antithetic)` and
  `simulate_bs_basket(sigmas, corr, rate, div_yields, obs_times, n_paths, seed,
  antithetic) -> perf_assets (n_assets, n_paths, n_obs)`, exact log-normal sampling at
  the observation dates.
- `price_note(perf, spec, discount_factors, antithetic, target_price=None,
  return_influence=False)`: legs A and K, price, solved coupon and its per-path influence.
- Antithetic layout: first half of the paths from Z, second half from -Z
  (`autocall.product.mc_estimate(values, antithetic=True)` relies on it).

### `autocall.mc.slv` (stochastic local volatility; exported lazily by `autocall.mc`)
- `VarianceFactor.from_heston(params)`: the normalised variance factor (long-run mean 1).
- `calibrate_leverage(market, heston, eta, n_particles, seed, obs_times, steps_per_year, ...) ->
  Leverage`: particle method, the leverage stored as a `LocalVolTable` at the start of every Euler
  step, `conditional_mean` the local-linear kernel estimate of E[V | X] with shrinkage.
- `simulate_slv(leverage, factor, eta, fwd, spot, obs_times, n_paths, steps_per_year, seed=0,
  antithetic=True, ..., vol_cap=None, scheme=None)` and `simulate_heston(params, ...)`. Variance
  schemes `SCHEMES`: `"qe"` (default, `DEFAULT_SCHEME`: Andersen's quadratic-exponential scheme with
  martingale correction, `PSI_C`, central `GAMMA1` / `GAMMA2`, the leverage frozen over each step)
  and `"full_truncation"` (kept for comparison). Random numbers: Z1 from the per-batch streams of
  `simulate_local_vol`, the orthogonal normal from one extra stream per batch (`PERP_STREAM_KEY`),
  so the same seed, `n_paths` and `batch_size` give common random numbers against local vol and
  across eta; eta = 0 reproduces `simulate_local_vol` bit for bit.
- Repricing checks against local-vol paths on the same random numbers: `digital_check`,
  `vanilla_check`, `strike_vanilla_check`, `summarize_checks` (the original rule) and
  `autocall.mc.slv.repricing_gate_v2` with `gate_v2_points` and `bonferroni_z` (the rule
  `GATE_V2_RULE`, written before the first run that used it); `forward_start_vols`.
- Entry point `scripts/run_model_risk.py` (`results/metrics/model_risk.json`): the coupon band over
  the mixing fraction is quotable only when `band_bp.quotable` is true under `band_bp.rule`
  (`repricing_check_v2`); the headline coupon stays the local-vol one. Its jobs run in a process pool
  (`--workers`, `AUTOCALL_MC_WORKERS=1` inside each, results independent of the count) whose workers
  load the date the main process resolved; besides the reference leverage it publishes leverage
  replicates calibrated on other particle seeds (`REPLICATE_CALIBRATION_SEEDS`), an order of
  magnitude of the particle noise, not a standard error. A parameter sensitivity (`SENSITIVITIES`:
  rho +/- 0.2, kappa x 0.5 and x 2 at eta = 1) whose bumped value leaves the `HestonParams` domain or
  the calibration bounds (`autocall.market.heston.LOWER`, `UPPER`) is not run and never clipped
  (`build_jobs`, `bump_outside_reason`): its `parameter_sensitivity` entry carries `computed` false,
  `bumped_value`, `reason`, null results and `verdict` "not run", the assumptions name it
  (`sensitivity_assumption`), and every other job is unchanged.

### `autocall.pde`
- `price_pde(market, spec, grid=REFERENCE_PDE, y0=1.0, t_start=0.0, strike_spot=None,
  missed_coupons=0, coupon_rate=None, store_times=None, local_vol=None, funding_spread=0.0) ->
  PDEResult` (legs A and K, `coupon_for_target`, `price_at`, value grids per memory state as
  `ValueGrid` at `store_times`; `t_start` and `strike_spot` value a seasoned note).
- `price_european(market, T, payoffs, grid)` (`EUROPEAN_KINDS`), `greeks_pde(market, spec,
  coupon_rate, grid, bumps=PDE_BUMPS, sticky="moneyness")` and `spot_profile` (noise-free Greeks),
  `apply_observation` (the payoff's backward-induction twin, tested against `autocall.product`),
  `PDEGrid` and `REFERENCE_PDE` (the reference grid), `interp_cubic`.
- Entry point `scripts/run_pde.py` (`results/metrics/pde.json`: PDE against Monte Carlo, grid and
  domain convergence).

### `autocall.backtest`
- `load_sx5e_history() -> pd.Series`, `load_stock_history(ticker) -> pd.Series`,
  `load_basket_history(tickers)`, `load_sx5t_history`, `load_sx5e_gross_return_history`,
  `read_dividend_points`, `dividend_coverage`, `decrement_series`, `series_gaps`,
  `launches_on_continuous_series`.
- `run_backtest(prices, spec, coupon_rate, launch_start, launch_end) -> pd.DataFrame`
  (one row per launch date), `summarize(df, spec) -> dict`, `irr`, `observation_positions`.

### `autocall.surrogate`
- Worst-of family priced under multi-asset Black-Scholes; network learns the two legs
  of the affine price (redemption leg A and coupon annuity K), price = A + c K.

### `autocall.surrogate.teachers` (teachers beyond Black-Scholes; model modules imported on demand)
- A teacher is a risk-neutral Monte Carlo model of the worst-of family of `autocall.surrogate.data`
  (three assets that share every parameter, annual observations, the payoff rules `PAYOFF_RULES`,
  flat rate and dividend yield, legs A and K) from which one network learns. `TEACHER_NAMES`: `bs`
  (the published sampler behind the same interface), `merton`, `heston`, `bates`, `cev`, `regime`.
  `get_teacher(name)` imports `autocall.surrogate.teachers.<name>` on first use; each model module
  defines `sample_assets` (per-asset performances), `sample_worst_of`, `bs_limit` and its `TEACHER`.
  The package adds to `autocall.surrogate` and changes none of its modules: the published
  Black-Scholes network, its files and `surrogate.json` stay as they are. The equations are in
  `docs/methodology.md`, section 11.
- Columns (`autocall.surrogate.teachers.base`). A `Feature` has a domain `[lo, hi]` (the box of the
  test set and of the input normalisation of the network), hard limits `[hard_lo, hard_hi]` (where
  the model is valid: a widened training box never leaves them), a `transform` of `TRANSFORMS` (a
  correlation enters the network as sqrt(1 - x)) and an `integer` flag (the maturity only). `rate`,
  `div` and `barrier` are in every teacher (`REQUIRED_FEATURES`; `RATE`, `DIV` and `BARRIER` have
  the ranges of `autocall.surrogate.data.Domain`), the integer `maturity` is the last column
  (`MATURITY`), and a correlation column comes from `correlation_feature` (hard limits
  `CORRELATION_LIMITS`). A `Teacher` holds `name`, `label`, `features`, `sampler`, `scheme` (`kind`:
  exact, qe or log_euler; `steps_per_year` for a time-stepping scheme), `assumptions` (sentences,
  copied into the metrics) and `bs_limit` (Black-Scholes rows -> rows of the teacher at which its
  law is the Black-Scholes one), with `box(widen)`, `contains`, `rows`, `with_scheme`, `as_dict`.
- Sampler contract: `sampler(x, n_obs, n_paths, generator, antithetic=True) -> worst (n_points,
  n_paths, n_obs)`, the worst-of performance at t = 1..n_obs years for the raw rows `x` (n_points, d)
  in the teacher's column order, in the dtype and on the device of `x` (float64 or float32 on the
  CPU, float32 on MPS), each point with its own paths. Every asset stays on its forward, E[S_a(t)] =
  S_a(0) exp((r - q) t): exactly for an exact sampler, at every step for a time-stepping scheme
  (`heston`, `bates`: wherever the martingale correction of the QE step is defined, which is
  everywhere for `rho_sv` <= 0; `qe_branch_shares` counts the other path-steps). Antithetic layout:
  first half of the paths from the normals Z, second half from -Z; the draws that are not Gaussian
  (jump counts, the path of the regime chain) are shared by the two halves. The same generator
  state, shapes and scheme settings give the same paths (common random numbers across parameter
  bumps). An exact sampler refuses any scheme setting (TypeError); `steps_per_year` is the only
  setting of a time-stepping one (`Teacher.with_scheme`). `merton`, `heston` and `bates` refuse a
  row instead of returning numbers that are not finite. ValueError, before any draw: in `merton`
  for a `mu_j`, a squared `sigma_j` or a jump compensation (`lam` times `jump_compensator`, nothing
  without a jump) that is not finite, a negative `sigma_j` being accepted since it enters squared;
  in `bates` for a `mu_j` or a `sigma_j` that is not finite, a negative `sigma_j` or such a
  compensation; in `heston` and `bates` for Heston parameters outside the validity of the model.
  FloatingPointError, after the simulation: for a performance that is not a finite number, and for
  a drift (`merton`) or a log-performance (`heston`, `bates`) that is not finite, which could
  otherwise come out as performances of zero. A performance that underflows to zero is a finite
  number and is returned. A jump intensity that is negative or not finite is refused by
  `sample_jump_counts` (ValueError), once the normals are drawn.
- Generic functions of `base`, the twins of `autocall.surrogate.data` for any teacher (same
  conventions, same estimators from antithetic pair averages): `design(teacher, n, seed, widen)`
  (scrambled Sobol over `Teacher.box(widen)`), `boundary_mask`, `path_legs`, `training_labels`
  (few-path labels and their variance), `mc_legs` (point j seeded `seed + j`; keys `LEG_KEYS`; the
  paths in the dtype asked, the pair averages summed in float64 on the CPU) and `path_diagnostics`
  (on the paths of `mc_legs`: the probability that the note ends at each date, the knock-in
  probability, the mean worst-of performance given knock-in, the expected life and, when asked, the
  law of the worst-of performance at maturity, each with its standard error). On the `bs` teacher
  they return the arrays of the legacy `sobol_params`, `training_labels` and `mc_legs` bit for bit
  (one exception: a variance estimate that rounding leaves below zero is returned as zero), which
  pins the machinery to the published pipeline (`tests/test_teachers_core.py`). `TeacherMLP` is
  `autocall.surrogate.model.SurrogateMLP` with per-feature input transforms; `save_teacher_model`
  and `load_teacher_model` write and read `model.pt` and `model.json` (keys `MODEL_KEYS`), from
  which a model is rebuilt without importing its teacher. `jump_compensator` and
  `sample_jump_counts` serve the two jump models.
- The model modules. Columns are listed without `rate`, `div`, `barrier` and `maturity`; a domain is
  the named range of its module, and the metrics record it (`teachers.<name>.domain`).
  - `autocall.surrogate.teachers.merton`: `sigma`, `rho`, `lam`, `mu_j`, `sigma_j`. Black-Scholes
    plus log-normal jumps on dates common to the three assets (one Poisson process of intensity
    `lam`), the jump sizes of a date having the pairwise correlation `rho` of the Brownian motions.
    Exact sampling at the annual dates. Domains `SIGMA_RANGE`, `LAM_RANGE`, `MU_J_RANGE`,
    `SIGMA_J_RANGE`; zero is the hard lower limit of `sigma`, `lam` and `sigma_j`. Black-Scholes
    limit: `lam` = 0.
  - `autocall.surrogate.teachers.heston`: `vol0`, `rho`, `vol_inf`, `kappa`, `nu`, `rho_sv`. One
    variance factor common to the three assets (`vol0` and `vol_inf`: square roots of its initial
    and long-run values; `nu`: vol of vol of the normalised variance, xi / sqrt(theta)). An asset's
    Brownian motion is `rho_sv` times the variance's plus an independent part; `rho` is the pairwise
    correlation of these parts (the residual correlation, so that every point of the box is a valid
    model) and `asset_correlation(rho, rho_sv)` the correlation of two assets. Scheme: Andersen's QE
    with martingale correction, the torch twin of `autocall.mc.slv` (`qe_step_constants`,
    `qe_variance_step`, `qe_log_increment`; `PSI_C`, `GAMMA1`, `GAMMA2` read from there), one
    variance step per path for the three assets, `HESTON_STEPS_PER_YEAR` steps per year. Domains
    `VOL_RANGE` (both volatilities), `KAPPA_RANGE`, `NU_RANGE`, `RHO_SV_RANGE`; hard limits
    `KAPPA_FLOOR` and `RHO_SV_LIMIT`. Black-Scholes limit: `nu` = 0, `rho_sv` = 0, `vol0` = `vol_inf`.
  - `autocall.surrogate.teachers.bates`: the Heston columns, then `lam`, `mu_j`, `sigma_j`. The
    Heston model plus the Merton jumps, independent of the Brownian motions and of the variance, the
    jump sizes of a date correlated at the asset correlation. The Heston paths of
    `sample_log_assets`, the jumps of each year added exactly at the annual date. Jump domains of
    its own (`LAM_RANGE`, `MU_J_RANGE`, `SIGMA_J_RANGE` of this module, not those of `merton`).
    With `lam` = 0 the paths are those of the Heston sampler bit for bit.
  - `autocall.surrogate.teachers.cev`: `sigma`, `rho`, `beta`. Local volatility `local_vol`:
    sigma exp((beta - 1) X) with X = ln(S / F(t)) held inside the window `LOG_MONEYNESS_WINDOW`
    (the constant-elasticity form between half and double the forward, flat outside: the convention
    of `autocall.market.localvol.LocalVolTable` beyond its grid) and kept within `LOCAL_VOL_FLOOR`
    and `LOCAL_VOL_CAP`, guards that do not bind inside the domain. Log-Euler scheme, the volatility
    read at the start of the step, `CEV_STEPS_PER_YEAR` steps per year. Domains `SIGMA_RANGE`,
    `BETA_RANGE`. Black-Scholes limit: `beta` = 1. `window_share` and `cap_share` count the
    path-steps outside the window and at the cap; `realised_moments` returns path by path, on the
    recursion of the sampler and without changing its paths, the realised variance of an asset and
    the realised covariance of two, both taken on the Gaussian parts of the steps (the step sums
    behind the realised correlation of the anchors, defined with its rule below).
  - `autocall.surrogate.teachers.regime`: `sigma`, `rho`, `vol_ratio`, `rho_crisis`,
    `crisis_share`, `crisis_months`. Two states, calm and crisis, common to the three assets: a
    monthly Markov chain (`transition_probabilities`, from the stationary share of months in crisis
    and the mean length of a crisis; the state before the first month drawn from the stationary
    law), and within a month Gaussian log-returns with the volatility (`sigma`, `vol_ratio` x
    `sigma`) and the pairwise correlation (`rho`, `rho_crisis`) of the state. Exact sampling at the
    annual dates given the number of crisis months of each year. Domains `SIGMA_RANGE`,
    `VOL_RATIO_RANGE`, `CRISIS_SHARE_RANGE`, `CRISIS_MONTHS_RANGE`; hard limits `CRISIS_SHARE_LIMITS`
    and `CRISIS_MONTHS_FLOOR`, inside which the chain is always valid (`MAX_P01`). Black-Scholes
    limit: `vol_ratio` = 1 and `rho_crisis` = `rho`.
- `autocall.surrogate.teachers.anchors`: the scenarios of the comparison across teachers and the
  rules that take a Black-Scholes point to each teacher.
  - Inputs. `SCENARIOS`: the base point of the published surrogate (`BASE_POINT`, the
    `extrapolation.base_point` of `surrogate.json`) and one input moved at a time (barrier lower and
    higher, maturity shorter and longer, volatility higher); choices, not results. `ModelParameters`:
    what the maps take as given, fits and estimates made elsewhere (groups `PARAMETER_NAMES`, validity
    `PARAMETER_BOUNDS`). `ILLUSTRATIVE_PARAMETERS` are typed round values for the quick runs and the
    tests: flagged `parameters_are_illustrative`, never quoted.
  - Map from a level to the features: `match(teacher_name, bs_point, params, level,
    shock_correlation)` is the closed-form map from a level s, a volatility, to the features of the
    teacher (`FEATURE_NAMES`); rate, dividend yield, barrier and maturity are copied. With J2 =
    lam (mu_j^2 + sigma_j^2) and M = lam mu_j^2: `bs` sigma = s; `merton` sigma^2 = s^2 - J2;
    `heston` vol0 = vol_inf = s; `bates` vol0^2 = vol_inf^2 = s^2 - J2; `cev` sigma = s; `regime`
    sigma = s / sqrt(1 - p + p g^2), p the crisis share and g the volatility ratio. The map makes
    the expected realised variance per year, a jump J counted as J^2, equal to s^2, in closed form
    for every teacher but `cev` (`derived` recomputes it from a feature row). `shock_correlation`
    is the second input of the map of `cev` (None: rho_BS); it is refused for every other teacher.
  - Two level rules (`RULE_NAMES`, sentences `RULES`); the comparison runs under both. "variance",
    the primary rule (anchors under the key `scenarios`), equal average variance: s = sigma_BS for
    every teacher but `cev`, whose s solves log-contract variance -2 E[ln(S_T / F_T)] / T = sigma_BS^2
    (the expected realised variance of its scheme). "atm" (key `scenarios_atm`), equal at-the-money
    volatility: s solves single-asset at-the-money-forward Black implied volatility at the maturity
    = sigma_BS (`bs`: s = sigma_BS).
  - Realised-correlation rule, one notion for the six teachers: the expected realised covariance of
    the log-returns of two stocks over the expected realised variance of one is rho_BS. Closed form
    for five. `bs`: rho = rho_BS. `merton`: rho = (rho_BS s^2 - M) / (s^2 - M), the squared mean jump
    on a common date being variance the stocks share. `heston` and `bates`, with c the correlation
    of two asset Brownian motions (rho_BS for `heston`, (rho_BS s^2 - M) / (s^2 - M) for `bates`,
    whose sampler also correlates the jump sizes at c): rho_sv = rho_sv_index sqrt(c) and rho =
    c (1 - rho_sv_index^2) / (1 - c rho_sv_index^2), the leverage transfer (assumption: the variance
    factor is correlated with the stocks only through their common market factor; kappa and nu are
    those of the index fit). `regime`: rho = rho_BS - d w and rho_crisis = rho_BS + d (1 - w), d the
    correlation gap and w = p g^2 / (1 - p + p g^2) the share of the variance spent in crisis. `cev`
    has no closed form (`has_closed_form_correlation`): its three local volatilities differ along a
    path, so the correlation of its Brownian motions (the shock correlation, its feature `rho`) is
    solved until the realised correlation of its scheme is rho_BS. `realised_correlation` measures
    it, with its standard error, as the mean realised covariance over the mean realised variance
    of the paths (`realised_moments` of the `cev` module). Both are those of the Gaussian parts of
    the steps: with sigma_a the local volatility of asset a at the start of a step, the sum over
    the steps of sigma_a^2 dt, averaged over the assets, and rho times the sum of
    sigma_a sigma_b dt, averaged over the pairs. The squared drifts of the steps are left out,
    which is the quadratic-variation convention of the closed forms of the other teachers; a
    correlation measured on the whole step log-returns of the scheme would be slightly higher (the
    squared drifts add nearly the same amount to both sums: a consequence of the definitions, not a
    published measure).
  - Solved rather than closed form: the level of `cev` under "variance", the level of every teacher
    but `bs` under "atm", and the shock correlation of `cev` under both rules. Each solve runs on the
    teacher's own sampler, on the CPU in float64, with the same random numbers at every evaluation
    and a bracketing root finder, and its solution carries a standard error by the delta method.
    Levels: `find_level` / `solve_level` over `LEVEL_BRACKET` times sigma_BS to the tolerance
    `LEVEL_XTOL` (`LevelSolve`: `level`, `level_se`). Shock correlation: `find_shock_correlation` /
    `solve_shock_correlation` over [rho_BS, 1] (`CORRELATION_BRACKET`) to the tolerance
    `CORRELATION_XTOL` (`CorrelationSolve`); rho_BS = 0 and rho_BS = 1 are closed forms. For `cev`
    the sequence is: level at rho_BS, shock correlation at that level, level again at the solved
    correlation; the level rule then holds on the sample of the entry. The `realised_correlation`
    an entry publishes is measured at the final features on the random numbers the shock
    correlation was solved on (`monte_carlo.correlation_seeds`): it sits on rho_BS up to what the
    tolerance of the root finder and the move of the level between its two solves are worth, so
    its distance to rho_BS is no check of the rule. Its standard error, `realised_correlation_se`,
    is the error of the rule: on paths no solve has seen, the realised correlation of the anchor
    is rho_BS within that error and the error of those paths.
    `smile_statistics` measures on the same kind of sample the single-asset smile of an anchor at
    the maturity (`SMILE_KEYS`: at-the-money volatility, volatility at the strike equal to the
    barrier, log-contract variance, each with its standard error). `n_paths` has no default
    (`ANCHOR_PATHS` for a full run, `QUICK_ANCHOR_PATHS` for a quick one, never below `MIN_PATHS`);
    the teacher number i of `TEACHER_NAMES` draws from `seed + i` for its levels (`ANCHOR_SEED`) and
    from `seed + CORRELATION_SEED_OFFSET + i` for its realised correlation, a seed no level uses.
  - Breaches. A rule that cannot be met (a jump variance above s^2, a correlation outside
    `CORRELATION_LIMITS`, c below zero, no solution in the bracket of a root finder, which is the
    case of the shock correlation for a negative rho_BS) is never clipped silently: the nearest
    valid value is used and a sentence is recorded with the anchor (`Anchor.breaches`,
    `LevelSolve.breaches`, `CorrelationSolve.breaches`). Whether an anchor lies inside the domain
    of its teacher is another question (`inside_domain`, `outside_domain`).
  - Block of the metrics: `build_anchors(params, scenarios, teachers=None, n_paths=..., seed=...)`
    returns `matching_rules`, `rules`, `parameters`, `parameters_are_illustrative`, `monte_carlo`
    (paths, seeds of the levels and of the correlations, device, dtype, brackets and tolerances of
    the two kinds of solve) and, under `scenarios` and `scenarios_atm`, the same scenarios in the
    same order, each with one entry per teacher: `features`, `breaches`, `inside_domain`,
    `outside_domain`, `derived`, `level`, `level_se`, `level_evaluations`, `smile` and
    `correlation_solve` (null where the correlation is a closed form, i.e. for every teacher but
    `cev`; else the keys `CORRELATION_SOLVE_KEYS`: `shock_correlation`, `shock_correlation_se`,
    `evaluations`, `realised_correlation`, `realised_correlation_se`). `derived.return_correlation`
    is the closed-form realised correlation and stays null for `cev`. `anchors_from_metrics(doc)`
    reads the block back from a loaded `teacher_anchors.json`, or raises, naming what is malformed
    and the script to run (`scripts/train_teachers.py` reads its anchors through it); `feature_row`
    orders an entry as a row of its teacher.
- Entry points, both run by hand and neither part of the refresh.
  - `scripts/run_teacher_anchors.py` (`--date`, `--quick`, `--output`) writes `teacher_anchors.json`
    and `teachers_smile_fit.png`: what ties each teacher to data of the repository. On the quotes
    the Heston fit selects, a flat volatility, the Merton and the Bates fits of
    `autocall.market.jumps`, and the Heston parameters re-read from `model_risk.json`, not refitted
    (`eurex_fit`; `eurex_fit.heston.reproduces_model_risk` compares the recomputed RMSE with the
    published one). The elasticity of `cev` and its local volatility at the forward, solved on the
    at-the-money volatility and the skew of the calibrated surface at one maturity (`cev_anchor`;
    `CEV_MATURITY`, `SKEW_MONEYNESS` of the script). The regimes and the tail statistics of the
    basket closes, cut at the valuation date (`autocall.analysis.regimes`; `regimes`,
    `tail_statistics`). Then `model_parameters` and the block of `build_anchors` (`anchors`) with
    its three checks, reported and never moved: `domain_check`, `rule_breaches`,
    `anchors_on_hard_limits`. A two-state fit stops the run, with nothing written, in three cases
    read in this order (`require_usable_fit`): it did not converge, a state is on its floor, or a
    state is never left, so that its mean length is not finite (the message names the state and
    its key under `hmm`, `crisis_months` or `calm_months`). A mean length that is finite but longer
    than the series passes these three and is stopped by the bootstrap of
    `autocall.analysis.regimes` (`bootstrap_two_state_hmm`), again before anything is written. A
    `--quick` run without `--output` writes to a temporary directory, never over the published
    file.
  - `scripts/train_teachers.py` (`--teachers`, `--quick`, `--output`, `--reuse-model`,
    `--reuse-test-set`, `--skip-comparison`) writes `teachers.json`, the networks under
    `results/surrogate/teachers/<name>/` (`model.pt`, `model.json`, `test_set.npz`, `block.json`),
    three figures and two tables (results table below). For each of the five new teachers, the
    recipe of the published Black-Scholes network with its sizes, architecture and optimiser
    settings read from `scripts/train_surrogate.py`: few-path labels on the training box (the domain
    widened within the hard limits), the fit, a precise Monte Carlo test set on the domain and
    outside it, accuracy by zone, speed at equal precision, and three checks: `nested_bs_check` (the
    teacher at its Black-Scholes limit against the `bs` teacher), `scheme_check` (time-stepping
    teachers: each step count against the finest grid, and an extrapolation to a zero step) and
    `test_set.dtype_check` (float32 against float64 on the same random numbers). Then the comparison
    of the six teachers on the scenarios of the anchors, once per level rule (`comparison`,
    `comparison_atm`, same layout). A full run reads `teacher_anchors.json` through
    `anchors_from_metrics` and stops at once when the file is absent or malformed; a quick run
    builds its anchors from `ILLUSTRATIVE_PARAMETERS` and says so. Before the long stages every
    anchor of both rules, every row of the scheme check and every moved anchor the comparisons
    price for the error of the solved inputs (below) is simulated with a few paths (`preflight`,
    `PREFLIGHT_PATHS`), on the CPU and on the device of the run. A row a sampler refuses stops the
    run, and so does an entry with a solved input whose features are not those its map gives at
    its recorded level and shock correlation (`input_moves`, within `MAP_TOLERANCE`): every failure
    is listed and nothing is computed. The anchors outside the domain of their teacher, where its
    network extrapolates, are listed. A run on some teachers re-reads the finished block of the
    others (`block.json`). The weights `model.pt` of the teachers are git-ignored, unlike the
    published `results/surrogate/model.pt`, and a refresh neither replaces nor archives anything
    under `results/surrogate/` (`SEEDED_READONLY` in `scripts/refresh.py`).
  - Comparison (`comparison`, `comparison_atm`): one Monte Carlo run per scenario, teacher and rule.
    Each entry has a seed of its own (the seed of its teacher for the rule, `COMPARISON_SEEDS`,
    plus the index of the scenario: `seed_rule`), so that no two entries share their paths, the
    two rules included; the runs an entry adds for the error of its solved inputs (next item)
    share its seed by design. An entry holds the anchor it prices (`features`, `level`, `level_se`,
    `smile`, `breaches`, `derived`, `correlation_solve`, `inside_domain`, `outside_domain`), A, K,
    the fair coupon at `TARGET_PRICE`, the price at the Black-Scholes fair coupon and the
    diagnostics of `path_diagnostics`, each with its Monte Carlo standard error, the gaps to the
    Black-Scholes entry of the same scenario (two independent estimates: the standard errors add
    in quadrature) and the teacher's own network at the anchor.
  - Error of the solved inputs (`solved_inputs`, `input_moves`, `input_slopes`,
    `comparison_entry`). A run prices its anchor as given, but some inputs of an anchor are Monte
    Carlo estimates themselves. Solved inputs: the level of an entry whose `level_se` is positive,
    and the shock correlation of `cev` when its `shock_correlation_se` is positive; an input in
    closed form (standard error zero) or whose solve breached (standard error null) is priced as
    given. How: for each solved input the anchor is priced again at the input moved down and up,
    the other input held at its solved value: a level s goes to s (1 -/+ `LEVEL_BUMP`), a relative
    move, a shock correlation rho to rho -/+ `SHOCK_CORRELATION_BUMP`, an absolute one, and the
    moved anchor is the point `match` gives there. The moved runs take the seed, the path count,
    the device and the dtype of the entry: common random numbers with its own run. The slope of
    every estimated quantity in the input is the central difference between the two moved anchors,
    and the standard error of the input times the absolute slope, the error the input carries, is
    added in quadrature to the Monte Carlo error.
    Published: beside every standard error of the run of an entry (legs, fair coupon, price at
    the Black-Scholes coupon, diagnostics, tail, and their gaps to Black-Scholes), the total under
    the key `total_key` names, in which `_se` becomes `_se_total` and the unit `_bp` stays last
    (`fair_coupon_se_total`, `coupon_gap_to_bs_se_total_bp`). A gap carries the parts of its own
    entry, the Black-Scholes anchor having no solved input. The Monte Carlo keys keep their names
    and their values; the two are equal for an entry without a solved input, the Black-Scholes one
    among them. The standard errors an entry copies from its anchor (`level_se`, those of `smile`
    and of `correlation_solve`) describe the anchor itself, and the errors of the network are read
    at the anchor as given: neither has a total. The block `solved_inputs` of an entry holds, per
    input, `value`, `se`, `bump`, `difference`, `one_sided`, `between`, `refused`, `slopes` and
    `se_parts` (the slope and the error part of every estimated quantity); a comparison holds
    `solved_input_bumps`, `moved_runs`, `differences_not_central` and `seconds_of_moved_runs`.
    Fallback: a move that leaves the bracket of its solve or the hard limits of the teacher, that
    the map refuses, or that changes the number of breaches of the anchor (the map has a kink in
    between) is refused, never clipped. The difference is then one-sided, between the anchor and
    the one moved anchor that is left (`difference` forward or backward), recorded with the reason
    (`refused`) and listed in `differences_not_central`; when both moves are refused there is no
    slope (`difference` none, listed as well) and every total of the entry is null.
    Readers of the totals: the summary cells of a fair coupon, a coupon gap, a knock-in probability
    and a loss given knock-in (`summary_sources`), the error bars of the coupon-gap figure and of
    the tail figure (no bar without a total), and the comparison table, where each Monte Carlo
    standard error is followed by its total and each solved input has its bump, its kind of
    difference and the slope and error part of the fair coupon. Limits: the propagation is of
    first order, a slope is taken as exact, and the errors of two inputs are treated as
    independent.

### The app (`app/`, Streamlit, port 8766)
- `app/streamlit_app.py` sets the page up; `app/sections.py` is the layout (sidebar, About, one
  function per tab), with every number from `app/state.py` and every figure from `app/charts.py`
  (functions that return a matplotlib Figure, no pyplot state).
- `app/state.py`: cached data access and pricing helpers, no layout code. The snapshot is cached on
  `market_source()` (the date the pointer resolves to and the file's modification time, read on every
  rerun, so a running server picks up a refresh); simulated paths on the grid, the model inputs, the
  path count, the seed and the snapshot key, so a new barrier, trigger, memory switch or coupon
  reprices the same paths; `evaluate` and `compare` pair two variants that share a `paths_id` (common
  random numbers, else the independent combined error); the bank-book run (`risk`) keeps the bumped
  snapshots (`bumped_snapshot`) and the nine runs (`bumped_runs`); the surrogate is keyed on its files'
  modification times (`surrogate_key`). The files under `results/` are read on every rerun.

### Operations modules
- `autocall.runlock`: the run lock `results/.refresh.lock` (`flock(2)`, advisory). `hold(path,
  purpose)` is a context manager that yields the held `RunLock`, or None when the lock is the one
  the parent process holds (`AUTOCALL_RUNLOCK_HOLDER`, `HOLDER_ENV`; `inherited_holder`), and raises
  `LockBusy` otherwise when it is held; `read_holder`, `is_held`; a command refused because the lock
  is held exits `BUSY_EXIT_CODE` (75). `uv run python -m autocall.runlock` prints the holder.
- `autocall.refresh_contract`: the names that `scripts/refresh.py`, `scripts/health_check.py` and
  the app share: `STATUS_FILE`, `REFRESH_FAILURE_FILE`, `RUNNING_STALE_HOURS`, `RENDERED_DOCS`,
  `RENDERED_DOCS_FR`, `STALE_BANNER`, `STALE_BANNER_FR` and `STALE_BANNER_RE` (either banner), and the
  `shown` slot of a banner (`SHOWN_EN`, `SHOWN_FR`, `shown_phrase`, `shown_in_language`: readers print it
  in English whichever banner it came from). Assigned there only.
- `autocall.metrics_diff`: `diff_folders(a, b)` / `diff_files(a, b)` -> `MetricsDiff` (changed,
  added, removed and type-changed numeric leaves; `format_report`, `to_dict`). Left out: the
  `provenance` block and the duration keys matched by `DURATION_KEY_RE`. A changed leaf with a
  standard error beside it (`sibling_stderr`) gets z = change / sqrt(se_a^2 + se_b^2), which
  understates the significance of a change between two runs on the same seeds. Entry point
  `scripts/diff_metrics.py`; `publish` writes `results/history/<YYYYMMDD>/changes.json`.
- `autocall.results`: `save_metrics(section, data, inputs=None)`, `load_metrics`, `figure_path`,
  `provenance` (below), and the paths (`ROOT`, `RESULTS`, which `AUTOCALL_RESULTS_DIR` redirects to
  the refresh's staging copy).

## Analysis layer (`autocall.analysis`)

Every analysis runs from a script of `scripts/` that loads the snapshot, calls a module of
`autocall.analysis` and writes one metrics file.

- `autocall.analysis.config`: `BASE_SPEC`, `TARGET_PRICE`, `REFERENCE_MC` (the reference Monte
  Carlo settings: `n_paths`, `steps_per_year`, `seed`, `antithetic`) and `BASKET`. A result run on
  other settings records them.
- `autocall.analysis.pricer`: the one entry from a snapshot to a price.
  `simulate_perf(market, spec, model="local_vol", flat_sigma=None, y0=1.0, mc=REFERENCE_MC)`,
  `price`, `solve_coupon(market, spec, settings, mc) -> (coupon, stderr)` with `PricingSettings`
  (model, flat sigma, funding spread, target price), `discount_factors`, and the Greeks
  (`greeks`, `greeks_on_paths`, `bump_plan`, `GREEKS_RUNS`: nine runs on common random numbers,
  bumps `DEFAULT_BUMPS`, `sticky` passed to `MarketSnapshot.bumped`).
- `autocall.analysis.pricing` (`scripts/run_pricing.py`, `pricing.json`): the headline solve on
  `HEADLINE_MC` (`REFERENCE_MC` with more paths). Escalation: when the solved coupon's standard
  error exceeds `STDERR_TARGET_BP`, the base solve is repeated on the same seed with
  `escalated_paths` = n (se / target)^2 x `PATH_ESCALATION_SAFETY` paths, rounded up to
  `PATH_QUANTUM` and at least one quantum more, up to `MAX_HEADLINE_PATHS` (`--max-paths`; 0 keeps
  `--n-paths`); only the last attempt is used, every later block runs on its path count, and at the
  cap the file is published with `mc.stderr_target_met` false instead of failing (`mc.escalation`
  lists the attempts, `mc.escalation_rule` the text). Quote: `round_down_coupon` to
  `QUOTE_STEP_BP`; `rounding_stability` gives the distance of the solved coupon to the two
  neighbouring grid points in standard errors, resolved at `ROUNDING_RESOLVED_Z`. Greeks run on
  `REFERENCE_MC`. Implied flat vol of the note (`flat_bs.implied_flat_vol_of_note`): Brent root on
  [min, max] of `SWEEP_SIGMAS` with common random numbers; when that range does not bracket the
  local-vol coupon, the side that misses is widened geometrically by `FLAT_VOL_BRACKET_FACTOR` within
  `FLAT_VOL_HARD_RANGE` (`flat_vol_bracket`; a choice, not market data; `bracket_widening` lists the
  coupons read). Still unbracketed, its numbers and
  `flat_bs.skew_effect.implied_flat_vol_minus_5y_atm_forward_vol_vol_points` are null with the reason
  (`unavailable_reason`) and every other block is published. The price-versus-coupon grid
  (`coupon_curve_grid`) extends beyond 0-10 % only when a solved coupon falls outside it.
- `autocall.analysis.validation` (`validation.json`), `autocall.analysis.sensitivity`
  (`sensitivity.json`, variants on common random numbers with paired standard errors),
  `autocall.analysis.risk` (`risk.json`: bank book, hedges, bucketed vega `VEGA_BUCKETS`, crisis
  scenarios), `autocall.analysis.historical_terms` (`backtest_historical_terms.json`).
- `autocall.analysis.structuring` (`scripts/run_structuring.py`, `structuring.json`): a grid of terms
  (`MATURITIES`, `COUPON_BARRIERS`, `PROTECTION_BARRIERS`, `STEP_DOWNS`, `MEMORY_SETTINGS`), the
  product families (`FAMILY_OVERRIDES`) and the margin axis (`MARGIN_TARGETS`), all on one simulation
  per observation frequency on `REFERENCE_MC` (`Pricer`, `run_structuring`); maturities beyond the
  quoted expiries are dropped and listed.
- `autocall.analysis.market_history` (`scripts/run_market_history.py`, `market_history.json`): the
  base note re-struck and solved on every processed record up to the published date
  (`collect_records`, `build_history`), with moves between consecutive dates split by sequential
  substitution (`SUBSTITUTION_ORDER`); incremental, keyed on the record fingerprints, the settings
  and `code_fingerprint` of `PRICING_CODE`; the columns derived from a record without simulation
  (`DERIVED_KEYS`) are derived again on every reused date and must equal the stored ones.
- `autocall.analysis.hedging` (`scripts/run_hedging.py`, `hedging.json`): the short note delta-hedged
  with FESX at the PDE delta (`note_grids`, `simulate_hedge`, `hedge_launch`), in the model world,
  on SLV paths and on history (monthly launches); history standard errors by Newey-West
  (`newey_west_mean_se`, `newey_west_ols`, `subset_mean_se`, `HAC_LAGS_MONTHS`); every series cut at
  the valuation date (`cut_series`).
- `autocall.analysis.inlife` (`scripts/run_inlife.py`, `inlife.json`): a seasoned note valued by the
  PDE on every record from its strike date (`SeasonedNote`, `value_note`, `track_note`), daily P&L
  explain by substitution (`explain_pair`), the strike terms of the live note read from the archived
  `pricing.json` of its strike date (`read_strike_terms`, `history_roots`).
- `autocall.analysis.client` (`scripts/run_client.py`, `client.json`): scenario table, risk-neutral
  IRR distribution (`RISK_NEUTRAL_LABEL`), note against index and bond over the same holding periods,
  break-even.
- `autocall.analysis.benchmark` (`scripts/run_benchmark_terms.py`, `benchmark.json`): public term
  sheets of `data/reference/public_terms.json` (`load_public_terms`) checked (`retrieval_problems`,
  `starting_value_check`) and priced on the record of their own pricing date (`run_benchmark`,
  `STATUSES`); a gap is a finding, never a calibration target.
- `autocall.analysis.priips` (`scripts/run_priips.py`, `priips.json`): an estimate of PRIIPs type
  (`LABEL`): market risk measure (Category 3 bootstrap, `category3_estimate`), credit risk measure,
  summary risk indicator, entry cost and reduction in yield; performance scenarios not implemented
  (`SCENARIOS_NOT_IMPLEMENTED`); sources in `RTS_REFERENCE`.
- `autocall.analysis.regimes` (`scripts/run_teacher_anchors.py`, the `regimes` and `tail_statistics`
  blocks of `teacher_anchors.json`): historical statistics behind the regime teacher, estimated on
  the daily closes of the basket stocks (`BASKET`, `data/processed/basket_closes.csv` through
  `load_basket_history`; the script cuts them at the valuation date). Real-world estimates, never a
  risk-neutral calibration. `monthly_basket_returns` (monthly log-returns of the equal-weight
  basket) and `fit_two_state_hmm` (two-state Gaussian hidden Markov model of that series by EM from
  the fixed starts `DEFAULT_STARTS`, the best likelihood kept, states ordered calm then crisis by
  standard deviation; `HmmFit`: `crisis_share`, `crisis_months`, `std_ratio`, `converged`,
  `at_floor`, `to_dict`); `classify_months` (smoothed crisis probability above `CRISIS_THRESHOLD`)
  and `crisis_spells`; `regime_statistics` (per regime, annualised volatility of each stock and mean
  pairwise correlation of the daily log-returns of the months classified in it: `vol_ratio`,
  `rho_gap`); `bootstrap_two_state_hmm` (parametric bootstrap of the fitted chain: standard error and
  quantiles of the crisis share, of the mean crisis length and of the ratio of monthly standard
  deviations); `classification_bias_check` (what the reading of `vol_ratio` and `rho_gap` returns on
  histories simulated from the model itself, where both are known) and `basket_ratio_check` (the
  basket volatility ratio these readings imply, beside the monthly ratio of the fit): the two
  readings carry no standard error and are named so; `crisis_month_distribution` (exact law of the
  number of crisis months of a chain, the reference of the regime teacher's tests);
  `tail_statistics` (worst daily returns, joint falls, worst-of performance over rolling windows,
  tail correlation against its Gaussian benchmark; the windows overlap and are flagged as such).
  Every dict it returns is JSON without NaN: a statistic that does not exist is null.
- `scripts/run_dividends.py` (`dividends.json`, `autocall.market.dividends`) and
  `scripts/run_model_risk.py` (`model_risk.json`, `autocall.mc.slv`) have no module of their own in
  `autocall.analysis`.

Point in time: an analysis of valuation date D reads no row dated after D from the processed series
(`autocall.analysis.sensitivity.cut_at`, the `until` argument of `realised_stats`,
`realised_basket_inputs` and `load_proxy_inputs`, `cut_series`, `dividend_points_until`; the
client, benchmark and PRIIPs inputs cut at D; in the app, the realised worst-of windows and the
backtests cut at the date of the snapshot priced, `app/state.py` `realised_windows(asof)` and
`backtest(..., asof=)`). The hand-run `scripts/run_teacher_anchors.py` follows the rule: the
basket closes behind its regimes and its tail statistics are cut at D by the same `cut_at`
(function `basket_closes` of the script). Not cut: `run_backtest.py` (it backtests the whole
history on disk) and the calendar counts of the basket (`ops/README.md`, section 11).

Metrics conventions.
- A standard error sits beside its estimate as `<key>_stderr` (or `stderr`, `se`, `<key>_se`,
  `stderr_bp` beside `<key>_bp`, `paired_se_bp` for a paired difference): `autocall.metrics_diff`
  pairs them by these names.
- `assumptions` (list of strings, the modelling choices that are not market data) and
  `generated_by` (script path) in every file.
- `provenance`, added by `save_metrics` to every file it writes (`PROVENANCE_KEY`): `generated_at`
  (UTC), `git_commit`, `code_dirty` (over `CODE_PATHS` only), `uv_lock_sha256`, `versions` and the
  optional `inputs` fingerprints (`save_metrics(..., inputs={"market": snapshot.fingerprint()})`).
  No number to compare between runs: the diff leaves it out. Files written before the block existed
  and not regenerated since (`calibration.json`, `engine.json`, `surrogate.json` as of 2026-10-27)
  have none.
- Market-dependent files carry the business date they describe (`valuation_date`, or
  `settings.valuation_date`, `market.valuation_date`): the refresh post-check reads it
  (`DATED_SECTIONS` in `scripts/refresh.py`), never a provenance stamp.
- Runtimes are recorded with the load average beside them (`runtime_seconds` and the like); the
  diff ignores them.

## Results sections (`results/metrics/*.json`)

| File | Script | Content |
|---|---|---|
| `calibration` | `scripts/calibrate_market.py` | surface fit of the published date, arbitrage checks |
| `engine` | `scripts/bench_engine.py` | engine benchmark (runtimes, thread sweep) |
| `pricing` | `scripts/run_pricing.py` | headline coupon, quote, Greeks, issuer economics, schedule |
| `backtest` | `scripts/run_backtest.py` | historical backtest at the quoted coupon |
| `backtest_historical_terms` | `scripts/run_backtest_historical_terms.py` | coupon of each launch date on a proxy market |
| `validation` | `scripts/run_validation.py` | repricing of vanillas and Eurex settlements, time-step convergence |
| `sensitivity` | `scripts/run_sensitivity.py` | variants on common random numbers |
| `structuring` | `scripts/run_structuring.py` | grid of terms, families, margin axis |
| `risk` | `scripts/run_risk.py` | bank book, hedges, bucketed vega, scenarios |
| `pde` | `scripts/run_pde.py` | PDE pricer against Monte Carlo |
| `market_history` | `scripts/run_market_history.py` | coupon of every processed date and its moves |
| `dividends` | `scripts/run_dividends.py` | FEXD schedule, implied repo, dividend sensitivities |
| `benchmark` | `scripts/run_benchmark_terms.py` | public term sheets on their own pricing date |
| `client` | `scripts/run_client.py` | the investor's view |
| `priips` | `scripts/run_priips.py` | PRIIPs-type risk and cost estimate |
| `inlife` | `scripts/run_inlife.py` | seasoned-note value and daily P&L explain |
| `model_risk` | `scripts/run_model_risk.py` | Heston and SLV coupon band, repricing gate |
| `hedging` | `scripts/run_hedging.py` | delta-hedge simulation, model world, SLV, history |
| `surrogate` | `scripts/train_surrogate.py` | neural-network surrogate accuracy and speed |
| `teacher_anchors` | `scripts/run_teacher_anchors.py` | real-data anchors of the teachers beyond Black-Scholes: fits of the Eurex quotes (flat volatility, Merton, Heston re-read, Bates) with their errors overall, by moneyness bucket and by expiry, CEV anchor, regimes and tail statistics of the basket, model parameters, anchors of the comparison scenarios under the two level rules (level, smile and, for `cev`, correlation solve of each) with their checks; figure `teachers_smile_fit.png` |
| `teachers` | `scripts/train_teachers.py` | one network for each of the five teachers beyond Black-Scholes (training, accuracy by zone, speed at equal precision, Black-Scholes limit, scheme convergence, float32 check), comparison of the six teachers under the two level rules (Monte Carlo standard errors, and totals with the error of the solved inputs), summary; networks under `results/surrogate/teachers/<name>/`; figures `teachers_accuracy.png`, `teachers_coupon_gap.png`, `teachers_tail.png`; tables `teachers_summary.csv`, `teachers_comparison.csv` |

The refresh regenerates every file but `engine`, `surrogate`, `teacher_anchors` and `teachers`, in
the order of `ANALYSIS_SCRIPTS` (`scripts/refresh.py`, `ops/README.md`, section 1). These four are
written by scripts run by hand (`teacher_anchors` before `teachers`, which reads it); a refresh
carries them through and archives them as they are (the staging folder is seeded with copies of
the live metrics, figures and tables, so the figures and the tables of these scripts come through
as well), so `teacher_anchors` and `teachers` describe the run that wrote them, not the published
date: `teacher_anchors` carries its own `valuation_date`, which the post-check of the dated files
does not read (neither file is in `DATED_SECTIONS`), `teachers` records the one of the anchors it
read (`valuation_date` under the `anchors_source` of each comparison), and the Heston parameters
`teacher_anchors` re-read are those of the `model_risk.json` on disk at that run
(`eurex_fit.heston.reproduces_model_risk` records its date).

## Living data: sources and processed-file contracts

Goal: the project keeps running and stays current for years with minimal maintenance.
Principle: raw snapshots are archived as fetched (git-ignored), derived series are
committed in `data/processed/` and extended incrementally, every source has a health
check, and a failed source never produces a number: the last good snapshot stays in
use and is labelled stale.

Verified sources (details and licence notes in `docs/data_sources.md`):

| Need | Source | History | Update | Access |
|---|---|---|---|---|
| Option surface (strikes) | Eurex website statistics API, OESX (productId 69660) | last 21 business days only | daily | free, undocumented endpoint |
| Dividend futures | same API, FEXD (productId 54036) | 21 days | daily | free, undocumented |
| Index futures (forward cross-check) | same API, FESX (productId 34652) | 21 days | daily | free, undocumented |
| Index closes | `hbrbcpe.txt` (frozen 2016-10-04) + Yahoo `^STOXX50E` via yfinance (2007+) + STOXX `h_3msx5e.txt` / `h_3msx5t.txt` (rolling 3 months, official) | 1986+ | daily | free, STOXX ToS grey zone |
| Implied vol term structure | STOXX `h_v2tx.txt`, `h_v6i1.txt` .. `h_v6i8.txt` (VSTOXX 30d and 1M-24M sub-indices) | 1999-01-04+ | daily T+1 | free, undocumented path |
| Index dividend points | STOXX `h_sx5edd.txt` | 2015-12+ | daily | free, undocumented |
| Risk-free curve | ECB data API, dataflow YC (AAA and all-issuers spot curves), EST (euro short-term rate) | 2004-09+ (EST 2019-10+) | daily | free, documented SDMX API |
| Public term sheets (benchmark) | issuer documents read online, hashed, recorded by hand in `data/reference/public_terms.json` | per document | by hand | public documents, no local copy |
| Paid replacements when a free endpoint breaks | Databento `XEUR.EOBI` statistics (settlements since 2025-03-10, from USD 199/month), Deutsche Boerse Marketplace / Canari (2019-04+), OptionMetrics IvyDB Europe via WRDS (2002+) | | | paid, documented APIs |

Processed-file contracts (CSV, UTF-8, ISO dates, sorted, no duplicates, header row;
written only by `autocall.data`, read by everything else). Column order, key and column
types are those of `autocall.data.store.CONTRACTS` (the basket included:
`build.BASKET_CONTRACT` is its `basket_closes` entry), which `store.merge_series` enforces on
write and `store.read_series` uses to type the columns on read; a change starts there. A
contract may name a revision group (`ticker` for the basket; `source` for `sx5e_history` and
`sx5t_history`, label `yahoo` only); every other file is one group, the whole file. A wholesale
vendor revision (more than 5 % and at least 10 rows of a group on disk revised) is merged only
once accepted: automatically for a basket stock (a split re-adjusts every bar), by a human for
every other file (`scripts/fetch_data.py build --accept-revision FILE`); for a revision group
(a basket ticker, the Yahoo rows of an index history) only as a whole-group replacement carrying
every key on disk, so old- and new-basis values never mix (a whole file is merged as the refresh
carries it, so it is checked before it is accepted); a value outside the plausibility bounds
of its contract (VSTOXX 3 to 200 vol points, ECB rates -5 % to 20 %, SX5T, dividend points,
FEXD and FESX settlements within wide ranges; `sx5e_history` has none) is never written, nor a
unit change: values about 100 times or 1/100 of those on disk, on the rows a refresh revises or
the dates it appends, one median per series of `Contract.unit_series` (an ECB curve, a FEXD
maturity) (`autocall.data.store.check_units`, `Contract.unit_floors`: ECB curve and
ESTR, FEXD settlements, dividend points, SX5T and SX5E closes; `autocall.data.store.UnitChangeError`,
never waived by `--accept-revision`). The build logs every revision of a revision group and every
accepted wholesale revision in `build_checks.json` (below); module docstring of
`autocall.data.store`:

- `data/processed/sx5e_history.csv`: `date,close,source` (source in
  {stoxx_file, stoxx_3m, yahoo}); one row per TARGET trading day.
- `data/processed/sx5t_history.csv`: `date,close,source` (SX5T, the EURO STOXX 50 net
  return index; the gross return index is SX5GT; where available: Yahoo `SX5T.Z` to
  2015-12 and the rolling STOXX file; gaps allowed).
- `data/processed/vstoxx_term_structure.csv`: `date,V2TX,V6I1,V6I2,V6I3,V6I4,V6I5,V6I6,V6I7,V6I8` (vol in %, empty where missing; tenors 30d, 1M, 2M, 3M, 6M, 9M, 12M, 18M, 24M).
- `data/processed/ecb_yield_curve.csv`: `date,curve,tenor_years,zero_rate` long format,
  `curve` in {aaa, all}, tenors 0.25, 0.5, 1..10, 15, 20, 30 where published, rates in
  decimals, continuously compounded as published: the ECB YC spot rates are
  continuously compounded (series title "Svensson model - continuous compounding"), so
  `autocall.data.ecb` stores OBS_VALUE / 100 without conversion and its health check
  fails if the title stops saying so.
- `data/processed/ecb_estr.csv`: `date,rate` (decimal).
- `data/processed/sx5e_dividend_points.csv`: `date,dividend_points` (index points, STOXX).
- `data/processed/fexd_settlements.csv`: `date,maturity,settle`, long format (one row per
  business date and contract, key `date,maturity`; `maturity` is an ISO date): Eurex FEXD
  (EURO STOXX 50 index dividend futures) daily settlement prices in index dividend points,
  rounded to 2 decimals (the payload carries float noise on a 0.1 tick), contracts with a
  zero settlement dropped. Built by `autocall.data.build.build_fexd_settlements` from every
  archived `data/raw/eurex/<busdate>/fexd_overview.json` (`eurex_api.parse_fexd`); rows kept
  as published (TARGET business days). The December contract of a year settles on that year's
  dividend points, the March, June and September contracts are year to date
  (`autocall.market.dividends.quarterly_reading`). It is the only lasting record of these
  settlements beyond the API's 21-day window; read by `autocall.market.dividends` (`fexd_on`).
- `data/processed/fesx_settlements.csv`: `date,maturity,settle`, same layout: Eurex FESX (EURO
  STOXX 50 index futures, quarterly maturities, integer index points) from every archived
  `data/raw/eurex/<busdate>/fesx_overview.json`; read by
  `autocall.market.dividends.fesx_minus_parity` (the futures against the parity-implied forwards).
- `data/processed/basket_closes.csv`: `date,ticker,close,source`, long format (one row per
  date and ticker, key `date,ticker`; `ticker` and `source` strings, `close` float): daily
  Yahoo closes of the worst-of basket (`autocall.analysis.config.BASKET`: TTE.PA, MC.PA,
  SAN.PA), split-adjusted, not dividend-adjusted, not rounded; `source` in {yahoo,
  yahoo_chart_json}. Written only by `autocall.data.build.build_basket_closes` with
  `build.BASKET_CONTRACT` (= `store.CONTRACTS["basket_closes"]`), read through
  `autocall.backtest.history.read_processed_basket` / `load_basket_history`; merge rules and
  calendar in `docs/data_sources.md` (section "Processed file `basket_closes.csv`").
- `data/processed/sx5e_history_checks.json`: overlap checks (Yahoo vs frozen STOXX file, Yahoo
  vs STOXX 3-month file), rows by source and the reproduction check against the raw splice,
  written by `autocall.data.build.build_sx5e_history` (keys in `docs/data_sources.md`).
- `data/processed/build_checks.json`: append-only log of the vendor revisions of rows already
  on disk (`file`, `ticker` (the vendor series), `kind` rows | whole_group_replacement |
  whole_file_revision, counts, revised date range, `accepted` for an accepted wholesale one), written by `autocall.data.build.append_revisions` (through `merge_logged`, before the
  CSV it describes) at every build, with an empty `revisions` list until a vendor revises a
  row, read by `store.read_build_checks` / `store.recorded_revisions` and the informational
  `quality vendor_revisions` health check.
- `data/processed/market_<YYYYMMDD>.json`: one calibrated record per valuation date, full (the
  published date: quotes included) or compact (every other archived date: no quotes, a
  `calibration` block; section "Module interfaces", `autocall.market`), written by
  `scripts/calibrate_market.py` (`--all-missing --until D`: the archived dates without a record,
  oldest first, as compact records, then D as the full snapshot). The CSV contracts do not describe
  it; its schema is `COMPACT_KEYS` / `CALIBRATION_KEYS` of `autocall.market.snapshot`.
  `data/processed/market_latest.json` holds `{"valuation_date", "file", "written_at"}` (`file` must
  be the `market_<YYYYMMDD>.json` of that date, otherwise readers fall back to the newest file by
  name).
- `data/reference/public_terms.json`: the hand-entered provenance store of the benchmark (one entry
  per public document: url, sha256 of the bytes read and its source, date read, terms, disclosed
  values; `autocall.analysis.benchmark.REQUIRED_FIELDS`); the documents themselves are not kept in
  the repository (`docs/data_sources.md`, section "Public term sheets").
- `data/raw/<source>/<YYYYMMDD>/...`: raw files as fetched, never overwritten with other bytes
  (`autocall.data.store.write_raw`: a differing re-download is kept out and reported as kept; a STOXX,
  Yahoo or ECB file is replaced only by a fetch the same UTC day; Eurex business-date folders are
  immutable), plus `manifest.json` (fetched_at UTC, url actually requested, http status, sha256, byte
  size); git-ignored.
- `results/history/<YYYYMMDD>/`: archive of each published refresh, `metrics/*.json`,
  `figures_manifest.json` (name, sha256 and size of each `results/figures/*.png`; no PNG is
  copied, the figures are regenerable from the code and the committed data),
  `archived.json` (layout, counts, sources, post-checks accepted by a human) and `changes.json`
  (the numeric changes against the previous archived date, `autocall.metrics_diff`); decided and
  implemented on 2026-10-26 (`archive_results` in `scripts/refresh.py`, `ops/README.md`,
  section 8). `results/metrics/` and `results/figures/` stay the latest.
- `results/timeseries.csv`: one row per published refresh, columns `TIMESERIES_COLUMNS` of
  `scripts/refresh.py`: `valuation_date`, `refreshed_at`, `spot`, `zero_rate_1y` .. `zero_rate_5y`,
  `div_yield_1y` .. `div_yield_5y` (implied q), `atm_fwd_vol_1y` .. `atm_fwd_vol_5y`,
  `skew_90_110_1y`, `skew_90_110_5y` (vol points), `coupon_solved`, `coupon_solved_stderr`,
  `coupon_quoted`, `expected_life_years`, `p_capital_loss`, `calibration_rmse_vol_points`,
  `arbitrage_passed`, `source_eurex`, `source_stoxx`, `source_yahoo`, `source_ecb` (each source's
  status). Rates, yields and vols are decimals.
- `results/.refresh-publish.json`: journal of a publish under way (`PUBLISH_JOURNAL` in
  `scripts/refresh.py`), written before its first rename and rewritten with `committed: true` at its
  commit point; a run killed inside publish leaves it, and the next run's startup repairs roll that
  publish back or finish it; git-ignored.

One writer at a time: a refresh, the fetch and build commands, the calibration and the backup
take the run lock (`autocall.runlock`) and refuse to start while another process holds it
(`ops/README.md`, section 3). A full refresh given `--lock-wait-minutes N` (default 0; the launchd
wrapper passes 15) first waits up to N minutes for a writer that is not a refresh; another refresh
running is refused at once (a running status whose run died while another writer holds the lock is
not one: that writer is waited for, and `scripts/health_check.py` and the app report that run as
dead), and `--only` never waits. The refresh's subprocesses inherit the lock
(`AUTOCALL_RUNLOCK_HOLDER`) but not `AUTOCALL_BACKUP_DIR` or `AUTOCALL_PING_URL` (`CHILD_ENV_DROPPED`
in `scripts/refresh.py`). The off-machine backup (`scripts/backup_raw.py`) writes one
`eurex/<YYYY>/<YYYYMMDD>.tar.xz` per complete Eurex date, a `<YYYYMMDD>.v<N>.tar.xz` when a backed-up
date's folder later changes (the earlier archives listed under `previous` in `MANIFEST.json`;
restore uses the newest), plain copies of the frozen raw files, and one content-addressed xz object
(`objects/<sha[:2]>/<sha256>.xz`, earlier versions kept under `previous`) per distinct content of
the STOXX rolling 3-month archives (`data/raw/stoxx/<date>/h_3msx5e.txt`, `h_3msx5t.txt`, manifest
section `rolling`) and of the working-tree state git may not hold yet (`data/processed/**`,
`results/history/**`, `results/timeseries.csv`, section `worktree`; `restore --worktree-to DIR`)
(`ops/README.md`, section 9).

Health checks before a refresh is accepted: every source reachable or explicitly
skipped; parsed dates monotone and recent; overlap cross-checks (Yahoo vs STOXX 3-month
file within 0.05%); calibration RMSE below 0.3 vol points; arbitrage grids pass;
solved coupon within 150 bp of the previous refresh for a gap of one week, the limit growing
with the square root of the gap in weeks up to 300 bp, unless the 5y ATM vol moved more than
3 points or the 5y zero rate or dividend yield more than 50 bp (otherwise human review:
`--accept-coupon-drift <valuation date>` accepts it, recorded in the status file and the
history folder); every market-dependent metrics file dated the valuation date; all tests green
(the whole suite, run with `AUTOCALL_REFRESH_GATE=1` against the staged metrics). A failed check
leaves `results/metrics/` and the documents untouched and writes `results/refresh_status.json`
with the reason (and `results/refresh_failure.json`). Every document template
(`docs/templates/*.tmpl`, targets `RENDERED_DOCS`) is rendered from the staged metrics, its
assertions included; a render error does not block the metrics: they are published and the
documents keep their previous text under a one-line stale banner (`ops/README.md`, section 1,
"Documents").
