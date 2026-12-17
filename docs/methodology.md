# Methodology

How each number of this project is computed: the equations, the conventions and the modules that implement them.
It contains no result: every figure of the project is in `results/metrics/*.json`, written by
a script through `autocall.results.save_metrics`, and the settings that fix a run are named here, never quoted
(`autocall.analysis.config.REFERENCE_MC`, `autocall.analysis.config.TARGET_PRICE`, `autocall.analysis.pricing.HEADLINE_MC`).
`tests/test_doc_refs.py` checks that every module and name cited below exists, that this file holds no result
number, and a few of the identities it states against the code. Where an equation is a modelling choice rather than a
derivation, it says so.

The note is the reference product of `docs/design.md`: annual observations, an autocall trigger, a conditional coupon with
memory above a coupon barrier, a European protection barrier at maturity. The payoff lives only in `autocall.product`;
every other module that needs it calls it, or is a vectorised twin tested for equality against it.

## Notation

| Symbol | Meaning |
|---|---|
| $S_t$, $S_0$ | index level, initial fixing (the strike date close) |
| $T$, $t$ | time in years, ACT/365 from the valuation date (from the strike date inside a payoff) |
| $F(T)$, $\mathrm{DF}(T)$ | forward and discount factor of maturity $T$, read from the market snapshot |
| $k = \ln(K/F(T))$ | log forward moneyness |
| $w(k,T) = \sigma_{\mathrm{imp}}^2(k,T)\,T$ | total implied variance |
| $N_y$ | observations per year (`obs_per_year`); $n$ observations in all, $t_i = (i+1)/N_y$ |
| $P_i$ | performance $S_{t_i}/S_0$ at observation $i$ (the worst performance of the basket for a worst-of) |
| $c$ | annual coupon rate, per unit of notional |
| $H_c$, $H_p$ | coupon barrier, protection barrier; $B_i$ the autocall trigger of observation $i$ |

Prices and cash flows are per unit of notional. Rates and dividend yields are continuously compounded.

## 1. Formal payoff

Module: `autocall.product` (`AutocallSpec`, `cashflow_components`, `path_values`).

With 0-based observation index $i = 0,\dots,n-1$ and a path $P_0,\dots,P_{n-1}$, let $\alpha_i \in \{0,1\}$ indicate that the
note is still alive at observation $i$ ($\alpha_0 = 1$). The trigger is $B_i = \max\!\big(B - \delta\,(i - i_0),\,0\big)$ for
$i_0 \le i < n-1$, with $B$ the first trigger (`autocall_trigger`), $\delta$ the step-down (`trigger_step_down`) and $i_0$ the
first callable observation (`first_call_obs` $- 1$); $B_i = +\infty$ before $i_0$ and at maturity.

Coupon. With memory, let $M_i$ be the number of consecutive observations before $i$ at which the coupon was not paid
(counted from the last payment, $M_0 = 0$). The coupon units paid at $i$ are

$$
U_i = \alpha_i\,\mathbf 1[P_i \ge H_c]\,(1 + M_i),\qquad M_{i+1} = \begin{cases}0 & \text{if } P_i \ge H_c\\ M_i + 1 & \text{otherwise}\end{cases}
$$

(without memory $U_i = \alpha_i \mathbf 1[P_i \ge H_c]$). The cash coupon is $(c/N_y)\,U_i$. A note called at observation $i$ still
pays that observation's coupon.

Redemption. For $i < n-1$ the note is called when $\alpha_i \mathbf 1[P_i \ge B_i] = 1$ and pays $R_i = 1$; then $\alpha_{j} = 0$ for
$j > i$. At maturity, if alive,

$$
R_{n-1} = \alpha_{n-1}\Big(\mathbf 1[P_{n-1} \ge H_p] + P_{n-1}\,\mathbf 1[P_{n-1} < H_p]\Big) = \alpha_{n-1}\Big(1 - (1 - P_{n-1})^{+}\,\mathbf 1[P_{n-1} < H_p]\Big),
$$

so the investor is long a zero-coupon bond and short a European down-and-in put struck at 100 % with barrier $H_p$ observed
at maturity only. Every other $R_i$ is zero.

Value. With $\mathrm{DF}_i$ the discount factors of the observation dates (the issuer funding spread, when there is one, is in them),

$$
V(c) = \mathbb E\Big[\sum_i \mathrm{DF}_i\,\big(R_i + \tfrac{c}{N_y}\,U_i\big)\Big] = A + c\,K,\qquad
A = \mathbb E\Big[\sum_i \mathrm{DF}_i R_i\Big],\quad K = \tfrac1{N_y}\,\mathbb E\Big[\sum_i \mathrm{DF}_i U_i\Big].
$$

The call dates $\alpha_i$ do not depend on $c$, so on a given set of paths the price is exactly affine in the coupon
(`PriceDecomposition`): $A$ is the redemption leg, $K$ the present value of one unit of annual coupon rate. This is what makes
the coupon solve of section 6 exact.

## 2. Put-call parity regression

Modules: `autocall.market.curves` (`parity_regression`, `build_curves`, `DiscountCurve`, `ForwardCurve`), `autocall.market.eurex`
(the settlement data), `autocall.market.implied` (`QuoteFilter`, `build_quotes`).

For each listed expiry $T_j$, European put-call parity $C(K) - P(K) = \mathrm{DF}\,(F - K)$ is regressed by ordinary least squares on
the strikes quoted on both sides near the money (the band $|\ln(K/S_0)| \le b\,\max(1,\sqrt{T_j})$ with `PARITY_BAND`, widened by a
fixed factor until `PARITY_MIN_STRIKES` strikes are used):

$$
C(K_l) - P(K_l) = a_j + b_j K_l + \varepsilon_l,\qquad \widehat{\mathrm{DF}}(T_j) = -\hat b_j,\qquad \hat F(T_j) = \hat a_j / \widehat{\mathrm{DF}}(T_j).
$$

The standard error of $\hat F = -a/b$ is the delta-method one, $\nabla g^\top \Sigma\,\nabla g$ with $g(a,b) = -a/b$ and $\Sigma$ the OLS
covariance. Between pillars $\ln \mathrm{DF}$ and $\ln F$ are linear in $T$ (so forward rates are piecewise flat), with
$\mathrm{DF}(0) = 1$ and $F(0) = S_0$, and the last segment is extrapolated. The implied zero rate and dividend yield are
$r(T) = -\ln \mathrm{DF}(T)/T$ and $q(T) = r(T) - \ln(F(T)/S_0)/T$. The seasonal option of the forward curve (built by `autocall.market.dividends`)
changes how the carry of an interval is spread between its pillars and nothing else: every pillar is reproduced.

Implied volatilities are the Black-76 inversion of the out-of-the-money settlements (puts for $K < F$, calls otherwise):

$$
C = \mathrm{DF}\,[F N(d_1) - K N(d_2)],\qquad P = \mathrm{DF}\,[K N(-d_2) - F N(-d_1)],\qquad d_{1,2} = \frac{\ln(F/K) \pm \tfrac12 s^2}{s},\ s = \sigma\sqrt T,
$$

(`implied_vol`: safeguarded Newton with a bisection fallback). `QuoteFilter` drops quotes below a minimum premium and outside a
moneyness band; every field is a modelling choice and is recorded in the calibration metrics.

## 3. The svi_theta surface and its arbitrage checks

Module: `autocall.market.ssvi` (`SVIThetaSurface`, `SSVISurface`, `fit_surface`, `arbitrage_check`, `durrleman_g`).

The surface is parametrised in total variance. Let $\theta(T) = w(0,T)$ be the at-the-money-forward total variance, interpolated
by a monotone cubic (PCHIP) through the origin and one node per expiry, extrapolated linearly after the last node. Every slice
parameter is a function of $\theta$ only, so that $\partial_T w = \theta'(T)\,\partial_\theta w$ and calendar no-arbitrage reads
$\partial_\theta w \ge 0$. The slice is a raw SVI

$$
w(k,\theta) = a + b\Big(\rho\,(k - m) + \sqrt{(k-m)^2 + \sigma^2}\Big),
$$

with $u = \theta/(1+\theta)$ and

$$
b = \beta\,u^{\gamma_b},\quad \sigma = s\,\theta^{\gamma_s}(1+\theta)^{1-\gamma_s},\quad m = \Big(\mu - \frac{\rho}{\sqrt{1-\rho^2}}\Big)\sigma,\quad
\rho(\theta) = \rho_\infty + (\rho_0 - \rho_\infty)\,e^{-\theta/\theta_\rho},
$$

and $a = \theta - b\,\big(\sqrt{m^2 + \sigma^2} - \rho\,m\big)$ so that $w(0,\theta) = \theta$. With $\mu = 0$, $\beta = \eta/2$, $\gamma_b = 1 - \gamma$,
$s = \sqrt{1-\rho^2}/\eta$, $\gamma_s = \gamma$ and constant $\rho$ it is exactly the SSVI slice of Gatheral and Jacquier (2014),
$w = \tfrac12\big(\theta + \rho\,\psi k + \sqrt{(\psi k + \rho\theta)^2 + (1-\rho^2)\theta^2}\big)$ with $\psi = \theta\varphi$,
$\varphi(\theta) = \eta\,\theta^{-\gamma}(1+\theta)^{\gamma-1}$ (`SVIThetaParams.from_ssvi`; the SSVI fit is the warm start). The extra freedom, the vertex
position $\mu$ and a smile width decoupled from the wings, lets the near-the-money skew be fitted without being tied to the wing slopes.
After the last expiry the slice shape is frozen and $w(k,T) = w(k,T_{\mathrm{last}}) + \theta(T) - \theta_{\mathrm{last}}$.

No closed-form arbitrage guarantee holds for `svi_theta` (it does for `ssvi`, by the theorems of Gatheral and Jacquier). The fit therefore minimises
the weighted vol residuals plus one-sided penalties, and `arbitrage_check` verifies the result on a dense $(k,T)$ grid:

- butterfly: the Durrleman function is non-negative,
  $g(k) = \big(1 - \tfrac{k\,w'}{2w}\big)^2 - \tfrac{w'^2}{4}\big(\tfrac1w + \tfrac14\big) + \tfrac12 w'' \ge 0$, with $w' = \partial_k w$ (the density of the
  slice in $k$ is $g(k)\,e^{-d_-^2/2}/\sqrt{2\pi w}$ with $d_- = -k/\sqrt w - \sqrt w/2$, hence non-negative);
- calendar: $\partial_T w \ge 0$ at fixed $k$, and the increments of $w$ along the $T$ grid are non-negative as a derivative-free cross-check;
- $w > 0$; wing slopes $b(1\pm\rho)$ non-decreasing in $\theta$ and below Lee's bound of 2 (Lee 2004, the moment formula).

The checks are numerical, on a grid, not a theorem: a violation between grid points is not excluded, which is why the grid is dense, extends past the quoted strikes and expiries, and
is recorded with the calibration.

## 4. Dupire local volatility in total variance

Module: `autocall.market.localvol` (`LocalVol`, `LocalVolSettings`, `LocalVolTable`, `dupire_components`).

With deterministic rates and dividends and the state $k = \ln(S_t/F(t))$, Dupire's formula (Dupire 1994) in total variance $w(k,T)$ at fixed $k$ is

$$
\sigma_{\mathrm{LV}}^2(k,T) = \frac{\partial_T w}{\,g(k,T)\,},\qquad
g = 1 - \frac{k}{w}\,w' + \frac14\Big(-\frac14 - \frac1w + \frac{k^2}{w^2}\Big)\,w'^2 + \frac12\,w'',
$$

and the denominator is exactly the Durrleman function of section 3 (Durrleman 2010; expand the square), so a surface free of butterfly and calendar arbitrage has a
finite, real local volatility. All derivatives are analytic, taken from the surface. For safety: below `LocalVolSettings.t_min` the local vol is frozen at its
value there (no quote exists before the first expiry), it is clipped to `[floor, cap]`, $g \le 0$ maps to the cap and $\partial_T w \le 0$ to the floor
(`LocalVol.binding` counts how often each binds). For speed the local vol is tabulated on a uniform $(t,k)$ grid and interpolated linearly in $t$, then in $k$, with $k$
clamped to the grid; `tabulation_error` measures the table against the exact formula off the nodes.

## 5. Log-Euler simulation on $Y = S/F$, with antithetic variates

Module: `autocall.mc.engine` (`simulate_local_vol`, `build_time_grid`, `simulate_black_scholes`, `simulate_bs_basket`).

Under the pricing measure with deterministic rates and dividends, $Y_t = S_t/F(t)$ is a driftless martingale, $dY = \sigma_{\mathrm{LV}}(\ln Y, t)\,Y\,dW$. With $X = \ln Y$
the scheme on the time grid $t_n$ (every observation date is a grid point) is

$$
X_{n+1} = X_n - \tfrac12\,\sigma_n^2\,\Delta t_n + \sigma_n\sqrt{\Delta t_n}\,Z_n,\qquad \sigma_n = \sigma_{\mathrm{LV}}(X_n, t_n),\qquad \text{perf}_i = Y_{t_i}\,F(t_i)/S_0 .
$$

The volatility is read at the start of the step; conditionally on $X_n$ the step is exactly log-normal, so $\mathbb E[Y_{n+1}\mid X_n] = Y_n$ holds step by step whatever the skew,
and there is no drift error. The marginals are exact only where $\sigma$ is piecewise constant on the grid: a state-dependent $\sigma$ leaves an $O(\Delta t)$ weak error,
largest on at-the-money digitals, which no standard error covers and which the time-step studies of `autocall.analysis.validation` measure against the grid. A spot bump $y_0 = 1+h$ starts $X$ at $\ln y_0$ and
keeps the strike at the original fixing (sticky strike).

Antithetic variates. The first half of the paths uses $Z$, the second half $-Z$ (`n_paths` is even). Any payoff statistic is estimated on the pair means
$\bar v_p = \tfrac12(v_p + v_{p+n/2})$, $\widehat{\mathrm{SE}} = \mathrm{sd}(\bar v)/\sqrt{n/2}$ (`autocall.product.mc_estimate`). Random numbers: one `SeedSequence(seed).spawn` stream per batch
of `batch_size` paths, so the paths depend on `(seed, n_paths, batch_size)` and on nothing else; the thread count is outside that contract. Bumped quantities keep all three (common random numbers).

## 6. Affine coupon solve and its delta-method standard error

Modules: `autocall.mc.engine` (`price_note`), `autocall.product` (`PriceDecomposition`, `solve_coupon`), `autocall.analysis.pricer`.

For a target value $P^\ast$ (`autocall.analysis.config.TARGET_PRICE`: the model value at issue; the note is issued at par and the difference is the issuer margin) the coupon is
the exact solution of $A + cK = P^\ast$ on the simulated paths,

$$
\hat c = \frac{P^\ast - \hat A}{\hat K},
$$

with $\hat A$, $\hat K$ the sample means of the per-path legs $A_p = \sum_i \mathrm{DF}_i R_{ip}$ and $K_p = \tfrac1{N_y}\sum_i \mathrm{DF}_i U_{ip}$. Both legs come from the same paths, so their covariance counts. The delta method gives
the per-path influence of the coupon,

$$
\psi_p = -\,\frac{(A_p - \hat A) + \hat c\,(K_p - \hat K)}{\hat K},\qquad \widehat{\mathrm{SE}}(\hat c) = \mathrm{SE}\big(\psi\big)\ \text{on the pair means},
$$

(from $d\hat c = -(d\hat A + \hat c\,d\hat K)/\hat K$). The difference of two coupons solved on the same random numbers (a bump, a variant) has the standard error of the paired
difference $\psi^{(a)}_p - \psi^{(b)}_p$, which is smaller than the quadrature of the two by the correlation of the paths (`price_note(..., return_influence=True)`). The
solve needs $\hat K > 0$: a note whose coupon is never paid has no coupon to solve.

Headline path count (`autocall.analysis.pricing`: `HEADLINE_MC`, `escalated_paths`). The headline solve starts on the paths of `HEADLINE_MC`. When its standard error
$s_k$ (in basis points, on $n_k$ paths) exceeds the target $s^\ast$ (`STDERR_TARGET_BP`), the solve is repeated on the same seed with

$$
n_{k+1} = \min\!\Big(\max\!\Big(q\,\Big\lceil \frac{n_k\,(s_k/s^\ast)^2\,\lambda}{q} \Big\rceil,\ n_k + q\Big),\ N_{\max}\Big),
$$

$q$ = `PATH_QUANTUM`, $\lambda$ = `PATH_ESCALATION_SAFETY`, $N_{\max}$ = `MAX_HEADLINE_PATHS`: the standard error falls as $n^{-1/2}$, so $n_k (s_k/s^\ast)^2$ paths would just meet the target and
$\lambda$ adds a margin. Only the last attempt is used; at the cap the result is published with its standard error and the flag `stderr_target_met` false. The stopping rule reads an
estimated standard error; whatever selection effect this has on the published estimate is not measured.

Quoted coupon. The term sheet prints the largest multiple of the quote step $\delta$ (`QUOTE_STEP_BP`) not above the solved coupon, $c_q = \delta\,\lfloor \hat c/\delta \rfloor$ (`round_down_coupon`). The quote depends on the
draw only if $\hat c$ crosses a grid point, so its stability is the distance to the nearer one in standard errors (`rounding_stability`),

$$
z = \frac{\min\big(\hat c - c_q,\ c_q + \delta - \hat c\big)}{\widehat{\mathrm{SE}}(\hat c)},
$$

and the quote is called resolved when $z$ is at least `ROUNDING_RESOLVED_Z`.

## 7. Common-random-number Greeks and bucketed vega with refit

Modules: `autocall.analysis.pricer` (`greeks`, `greeks_on_paths`, `bump_plan`), `autocall.analysis.risk` (`bucket_vol_market`, `VEGA_BUCKETS`), `autocall.market.snapshot` (`MarketSnapshot.bumped`).

Sensitivities are central finite differences of the path values $v_p = \sum_i \mathrm{DF}_i\,(R_{ip} + \tfrac{c}{N_y}U_{ip})$ of nine runs that share `(seed, n_paths, batch_size)` and the antithetic layout, so the
path differences are common random numbers:

$$
\hat\Delta = \overline{\tfrac{v^{\uparrow}_p - v^{\downarrow}_p}{2}},\qquad \hat\Gamma = \overline{v^{\uparrow}_p - 2\,v^{0}_p + v^{\downarrow}_p},\qquad \text{(same form for vega, rho and the dividend sensitivity)},
$$

each with the standard error of its pair means. Bumps (`DEFAULT_BUMPS`, quoted per unit as named in the result keys): spot $y_0 = 1\pm h$ with the barriers kept at the original fixing; vega is a parallel shift of the quoted
implied vols followed by a refit of the surface (the bump is on the data, not on the fitted parameters); rho and the dividend sensitivity shift the continuously compounded rate or yield (`sticky` selects moneyness or strike held fixed). The payoff is discontinuous (autocall and coupon
digitals, the barrier), so a pathwise derivative would miss the jump terms; the finite difference is the estimator, and the bump size is part of the definition of the number.

Bucketed vega. The same shift is applied only to the quotes whose expiry lies in a bucket of `VEGA_BUCKETS`, the quotes are repriced on the unchanged curves, and the surface is refitted from the base fit with a ridge on its shape
parameters (`BUMP_SHAPE_ANCHOR`), because the `svi_theta` objective has nearly flat directions. A parametric surface cannot move one bucket alone: the change of the refitted surface at the quotes outside the bucket is the leakage, reported with each bucket.

## 8. Hedge ratios

Module: `autocall.analysis.risk` (`bank_exposure`, `fesx_contracts`, `straddle_hedge`, `dividend_futures_hedge`); the simulated hedging experiment is `autocall.analysis.hedging`.

The bank is short the note, so its exposure to a sensitivity $s$ of the note price is $-N\,s$ for a notional $N$ (`bank_exposure` is the only place where the sign flips). The hedge ratios are the static first-order ones:

- index futures: the bank delta per $+1\,\%$ of spot, $\Delta_{\mathrm{EUR}}$, is $\Delta_{\mathrm{EUR}}/(0.01\,S_0)$ euros per index point; the contracts bought are $-\Delta_{\mathrm{EUR}}/(0.01\,S_0\,\pi_{\mathrm{FESX}})$ with $\pi_{\mathrm{FESX}}$ the point value (`FESX_POINT_VALUE`), the future assumed to track spot one for one;
- vega: the Black-76 vega of an at-the-money-forward straddle of maturity $T$ per unit of the index is $2\,\mathrm{DF}\,F\,n(d_1)\sqrt T/100$ per vol point, $n$ the standard normal density, with $d_1 = \sigma\sqrt T/2$; the straddles bought are $-\mathcal V_{\mathrm{EUR}}$ over that, in index units, divided by the option point value;
- dividends: for a shift $dq$ of the continuous yield the dividend points paid over a horizon of $H$ years move, to first order, by $S_0\,H\,dq$ (growth and compounding ignored), so a parallel exposure is hedged by a strip of the same number of dividend futures on each annual expiry.

These are sizes to flatten a first-order exposure, not a hedging strategy: gamma, the discontinuity at the barriers and the rebalancing cost are what `autocall.analysis.hedging` simulates.

Standard errors of the historical hedge (`autocall.analysis.hedging`: `newey_west_mean_se`, `newey_west_ols`, `bartlett_weights`, `subset_mean_se`). The history experiment hedges one note per monthly
launch over the note's life; two launches less than a maturity apart share market days, so their P&Ls are correlated and the naive standard error understates the noise.
With $u_i$ the deviations of the launch values from their mean and $p_i$ the launch positions in calendar months (`month_positions`), the variance of the mean is the Newey-West (HAC)
estimator with Bartlett weights,

$$
\widehat{\mathrm{Var}}(\bar u) = \frac{1}{n^2}\sum_{i}\sum_{j} w_{ij}\,u_i u_j,\qquad w_{ij} = \max\!\Big(0,\ 1 - \frac{|p_i - p_j|}{L+1}\Big),
$$

with bandwidth $L$ = `HAC_LAGS_MONTHS`, the length of the note's window in months (launches further apart hedge disjoint windows). On consecutive positions it is the textbook
$\big(\hat\gamma_0 + 2\sum_{l=1}^{L}(1 - \tfrac{l}{L+1})\hat\gamma_l\big)/n$; on any subset of integer positions the weight matrix is a principal submatrix of a positive semi-definite Toeplitz
matrix, so the variance is never negative. No small-sample correction (divisor $n$). The slope of the P&L on the realised-minus-implied vol gap is OLS on $[1, x]$ with the sandwich
$(X^\top X)^{-1}\big(\sum_i\sum_j w_{ij}\,e_i e_j\,x_i x_j^\top\big)(X^\top X)^{-1}$ on the residuals $e$, reported beside the naive $s^2 (X^\top X)^{-1}$, $s^2 = \sum e_i^2/(n-2)$.

Two limits are stated with the numbers. A subset of launches (a vol-gap bin, the launches with a capital loss) has deviations from its own mean that sum to zero, so when its launches are
close in time the HAC variance collapses towards zero although they count as little more than one observation: a subset quotes the larger of its HAC and naive errors, and for a
subset clustered in time even that is a lower bound. And with a bandwidth that is a large fraction of the sample, the HAC error is itself imprecise and normal critical values are
too optimistic (the fixed-$b$ asymptotics of Kiefer and Vogelsang 2005 give larger ones, not computed here): a ratio of a mean to its HAC error is reported as a ratio, not as a test at
a stated level. The errors at shorter bandwidths are reported beside it (`pnl_mean_stderr_by_lags`, `ols_slope_stderr_by_lags`); the slope's error need not grow with the bandwidth,
and the largest of them is the prudent reading.

## 9. Backtest and IRR

Module: `autocall.backtest.backtest` (`run_backtest`, `observation_positions`, `irr`, `summarize`), data in `autocall.backtest.history`.

One launch per trading day. A launch strikes at its close (initial fixing = that close, issue at par); observation $i$ is the first trading date on or after the calendar anniversary $\text{launch} + 12\,(i+1)/N_y$ months; cash flows come from `autocall.product.cashflow_components`
on the realised performance path (the payoff is not re-implemented). A launch whose last observation falls after the last data date is right-censored and excluded, and counted: keeping the recent launches that happen to have been called would overstate the call rate. Consecutive launches share
almost all of their price path, so the sample is a handful of independent windows, not thousands of observations (`summarize` reports the effective number of non-overlapping windows).

The internal rate of return of a launch is the effective annual rate $r$ solving

$$
\sum_k \mathrm{CF}_k\,(1+r)^{-t_k} = 1,
$$

with $t_k$ in ACT/365 years from the launch date, for an investor who pays 100 % at launch and receives the note's cash flows (no issuer default, fees or tax). With $\mathrm{CF}_k \ge 0$ the left side is strictly decreasing in $r$, so the root is unique and bracketed (Brent); $r = 0$
exactly when the cash flows sum to the price, and a note with no cash flow has $r = -1$.

## 10. Historical-terms proxy

Module: `autocall.analysis.historical_terms` (proxy inputs, `per_launch_outcomes`), with `autocall.backtest.backtest` for the dates and the IRR.

The question is what the coupon would have been on each launch date $d$, not what today's coupon would have paid. For each $d$ the coupon is solved for `autocall.analysis.config.TARGET_PRICE` under flat Black-Scholes on a proxy of the market of $d$, then the realised path is run through the payoff with that coupon. Every element of the proxy is an
assumption, repeated in the metrics:

- volatility: one flat $\sigma_d$ from the longest-tenor VSTOXX sub-index published on $d$ (fallback chain `VOL_FALLBACK`), one-day spikes rejected by `flag_vol_spikes`; no skew and no term structure beyond the index tenor. VSTOXX is a model-free (variance-swap type) volatility, so its level already embeds part of the skew;
- rate: the ECB AAA euro-area zero curve of $d$, interpolated in tenor at the observation times; $\mathrm{DF}(T) = e^{-r(T)T}$;
- dividend yield: trailing 12-month realised yield from the net-return and price indices, $q_d = \big[\ln(\mathrm{SX5T}_d/\mathrm{SX5T}_{d_1}) - \ln(\mathrm{SX5E}_d/\mathrm{SX5E}_{d_1})\big]/\tau$, $d_1$ the last common date at or before $d$ minus one year, $\tau = (d - d_1)/365$ (a documented fallback to dividend points, then to a constant);
- forward: $F(T) = S\,e^{(r(T) - q_d)T}$.

The coupon solve is section 6 on exact log-normal samples at the observation dates (`simulate_black_scholes`), one seed per launch date. The proxy is not a reconstruction of issued notes: it is a level and a calendar of terms, and its bias against today's calibrated surface is
measured (`bias_quantification`) rather than assumed away.

## 11. Neural-network surrogate

Modules: `autocall.surrogate` (`data`, `model`, `train`, `simulate`, `payoff`, `evaluate`); entry point `scripts/train_surrogate.py`.

The surrogate learns the two legs of the affine price of section 1 for a worst-of family under multi-asset Black-Scholes (the method of Huge and Savine 2020), so the price is $\hat A(\vartheta) + c\,\hat K(\vartheta)$ and the coupon for a target $P^\ast$ is $(P^\ast - \hat A)/\hat K$, with
$\vartheta = (\sigma, \rho, r, q, H_p, T)$ in the box `Domain`. The network is a multilayer perceptron with SiLU activations (`Architecture`); the correlation enters as $\sqrt{1-\rho}$, because the worst of $\sqrt\rho\,M + \sqrt{1-\rho}\,e_a$ carries a term linear in $\sqrt{1-\rho}$
(a square-root singularity at $\rho = 1$ that a smooth network fits in this variable and not in $\rho$).

The labels are unbiased few-path Monte Carlo estimates of $(A, K)$ at quasi-random parameter points (`sobol_params`, `training_labels`); minimising the mean squared error of standardised labels learns their conditional expectation, i.e. the legs. Only values are used: a pathwise derivative of a
discontinuous payoff misses the jump terms and is biased. Training is Adam with a cosine learning-rate decay and early stopping on a validation split (`TrainConfig`). The payoff of the labels is the torch twin `autocall.surrogate.payoff.cashflow_components`, tested for equality against `autocall.product.cashflow_components`.
The surrogate inherits the limits of the pricer it imitates (Black-Scholes, not the local-vol model) and of its box: accuracy is measured on a held-out test set against Monte Carlo labels that carry their standard errors, and the label variance is removed from the squared error (`error_stats`: the noise-adjusted RMSE), so that the noise of the reference is not counted as the surrogate's error; the behaviour outside `Domain` is measured, not assumed.

### Teachers beyond Black-Scholes: models and laws

Modules: `autocall.surrogate.teachers` (`base`, `bs`, `merton`, `heston`, `bates`, `cev`, `regime`, `anchors`), `autocall.market.jumps`, `autocall.analysis.regimes`; entry points `scripts/run_teacher_anchors.py` and `scripts/train_teachers.py`.

The Black-Scholes teacher above has a constant volatility and Gaussian returns: no smile, no jump, no volatility clustering, whereas the risk of the note sits in the tail, below the protection barrier. Five more teachers each add one ingredient
it lacks. Each one gets its own network, trained and tested by the recipe above (`TeacherMLP`: the same network, every correlation input entering as $\sqrt{1-x}$), and the six are then compared on the same notes. The family is the one of the
Black-Scholes teacher: three assets $a$ that share every parameter, a flat rate $r$ and dividend yield $q$, forwards $F_a(t) = S_a(0)\,e^{(r-q)t}$, annual observations, and a note written on the worst performance $P_i = \min_a S_a(t_i)/S_a(0)$.
Every sampler returns that worst performance at the annual dates and keeps each asset on its forward, $\mathbb E[S_a(t)] = F_a(t)$. Below, $\varepsilon_a$ are standard normals with one common pairwise correlation
(`autocall.surrogate.simulate.equicorrelate`), drawn afresh for each year or step.

Jumps on common dates (`merton`). Black-Scholes plus log-normal jumps (Merton 1976),

$$
\ln\frac{S_a(t)}{S_a(0)} = \big(r - q - \tfrac12\sigma^2 - \lambda\kappa_J\big)\,t + \sigma W_a(t) + \sum_{n=1}^{N(t)} J_{a,n},\qquad \kappa_J = \mathbb E\big[e^{J}\big] - 1 = e^{\mu_J + \sigma_J^2/2} - 1,
$$

with one Poisson process $N$ of intensity $\lambda$ for the three assets (a jump date is a market date: the three stocks jump together) and log jump sizes $J_{a,n} \sim \mathcal N(\mu_J, \sigma_J^2)$, independent from one date to the next, which
have at one date the pairwise correlation $\rho$ of the Brownian motions (an assumption). The drift gives up $\lambda\kappa_J$ a year, which keeps the forward. The common dates add $\lambda\mu_J^2$ a year to the covariance of two assets, so the
correlation of their log-returns over any horizon is $\big(\rho\,(\sigma^2 + \lambda\sigma_J^2) + \lambda\mu_J^2\big)/\big(\sigma^2 + \lambda(\mu_J^2 + \sigma_J^2)\big)$, above $\rho$ whenever the mean jump is not zero.

Stochastic volatility (`heston`). One variance $v$ for the three assets, a market volatility factor:

$$
d\ln S_a = \big(r - q - \tfrac12 v\big)\,dt + \sqrt v\,dW_a,\qquad dv = \kappa\,(v_\infty - v)\,dt + \xi\sqrt v\,dW_v,\qquad dW_a = \rho_{sv}\,dW_v + \sqrt{1-\rho_{sv}^2}\;dB_a,
$$

with Brownian motions $B_a$ independent of $W_v$ and of equal pairwise correlation $\rho_B$. This is the Heston model of section 13 (Heston 1993), $v_\infty$ being its long-run variance; the columns are $\sqrt{v_0}$, $\sqrt{v_\infty}$, $\kappa$, the vol of vol of the
normalised variance $\nu = \xi/\sqrt{v_\infty}$, the leverage $\rho_{sv}$ and the residual correlation $\rho_B$. Two asset Brownian motions have the correlation $\rho_{sv}^2 + (1-\rho_{sv}^2)\,\rho_B$ (`asset_correlation`); the input of the network is
$\rho_B$ and not that correlation, so that every point of the box is a valid model.

Stochastic volatility with jumps (`bates`; Bates 1996): the Heston log-return above, less $\lambda\kappa_J\,t$, plus the jumps $\sum_{n\le N(t)} J_{a,n}$ of the first model, $N$ being independent of the Brownian motions and of the variance, and the jump sizes
of one date being correlated at the correlation of two asset Brownian motions (an assumption).

Local volatility (`cev`). With $X_a = \ln(S_a/F_a(t))$,

$$
\frac{dS_a}{S_a} = (r-q)\,dt + \sigma_{\mathrm{loc}}(X_a)\,dW_a,\qquad \sigma_{\mathrm{loc}}(X) = \mathrm{clip}\Big(\sigma\,e^{(\beta-1)\,\mathrm{clip}(X,\,-\bar X,\,\bar X)},\ \sigma_{\min},\ \sigma_{\max}\Big),
$$

with $\bar X$ = `LOG_MONEYNESS_WINDOW`, $\sigma_{\min}$ = `LOCAL_VOL_FLOOR` and $\sigma_{\max}$ = `LOCAL_VOL_CAP` (`local_vol`). Inside the window, between half and double the forward, this is the constant-elasticity form $\sigma\,(S/F)^{\beta-1}$ (the constant elasticity of variance model of Cox 1996, written here on the level relative to the forward):
for $\beta < 1$ the volatility rises when the stock falls, and $\beta = 1$ is Black-Scholes. Outside the window it keeps its value on the edge (flat extrapolation in log-moneyness, as `LocalVolTable` beyond its grid): the elasticity describes
the skew around the forward and says nothing of the volatility far from it, where the form left alone would climb to the cap as the stock falls. The local volatility is a function of the level relative to the forward only, the same at every
date, like the Dupire one of section 4 in $k$: the rate and the dividend yield move the forward, not the smile. The floor and the cap are guards that do not bind over the domain; a bounded volatility makes $S_a/F_a$ a true martingale for every
$\beta$.

Two regimes (`regime`). One two-state Markov chain (regime switching in the sense of Hamilton 1989), calm ($k = 0$) and crisis ($k = 1$), common to the three assets, moves once a month. With $p$ the stationary share of the months spent in crisis and $m$ the mean length of a crisis in months,

$$
p_{11} = 1 - \frac1m,\qquad p_{01} = \frac{p\,(1 - p_{11})}{1 - p}
$$

are the probabilities of a crisis next month from a crisis month and from a calm one (`transition_probabilities`), and the state before the first month is drawn from the stationary law: the note is not struck knowing the regime. Within a month
spent in state $k$ the log-returns are Gaussian with volatility $\sigma_k$ ($\sigma_0 = \sigma$ in calm, $\sigma_1 = g\,\sigma$ in crisis, $g$ the volatility ratio) and pairwise correlation $\rho_k$, independent of the chain. The states differ by
volatility and correlation only: the drift is $r - q$ in both, and a change of regime carries no premium.

### Schemes and their checks

`Teacher.scheme` records how each law is sampled. The values of the constants this section names are published with each teacher rather than typed here: the steps per year and the switching threshold of the quadratic-exponential scheme under
`teachers.json: teachers.<name>.scheme`, the window and the guards of the local volatility in `teachers.<name>.assumptions`, and the target price of a fair coupon under `comparison.target_price`.

- Exact at the annual dates (`bs`, `merton`, `regime`). Nothing is monitored between two observations, and given what happened in a year its log-return is Gaussian. With $N_i$ jumps in year $i$ (`merton`) it is
  $(r - q - \tfrac12\sigma^2 - \lambda\kappa_J) + N_i\,\mu_J + \sqrt{\sigma^2 + N_i\,\sigma_J^2}\;\varepsilon_{a,i}$. With $\ell_i$ crisis months in year $i$ (`regime`; $12$ is `MONTHS_PER_YEAR`) it is

$$
(r - q) - \tfrac12 v_i + \sqrt{\tfrac{12 - \ell_i}{12}}\;\sigma_0\,\varepsilon^{0}_{a,i} + \sqrt{\tfrac{\ell_i}{12}}\;\sigma_1\,\varepsilon^{1}_{a,i},\qquad v_i = \frac{(12 - \ell_i)\,\sigma_0^2 + \ell_i\,\sigma_1^2}{12},
$$

  with $\varepsilon^{0}$ and $\varepsilon^{1}$ independent, correlated across the assets at $\rho_0$ and $\rho_1$. Only the chain is walked month by month, and it is the model, not a discretisation: these prices carry no time-stepping error.
- Quadratic-exponential scheme (`heston`): the scheme of section 13 (Andersen 2008, with its martingale correction), a torch twin of `qe_step_constants`, `qe_variance_step` and `qe_log_increment` of `autocall.mc.slv` with constants per parameter
  point, on the normalised variance $V = v/v_\infty$ with the flat leverage $\sqrt{v_\infty}$, in `HESTON_STEPS_PER_YEAR` equal steps a year. One variance step per path serves the three assets, each with its own normal, correlated at $\rho_B$. The
  twin takes the powers of the vol of vol out of the formulas, which makes $\nu = 0$ a regular point (the variance then follows its mean-reversion curve), and writes the exponential branch with the complementary error function. The variance has
  its exact conditional mean and variance at every step, and $\mathbb E[S_a(t)] = F_a(t)$ holds on any grid wherever the martingale correction is defined, which is everywhere for $\rho_{sv} \le 0$; the law of the performances carries a
  discretisation error that vanishes with the step.
- `bates`: the Heston paths, to which the jumps of each year are added at its annual date, exactly in law: given $N_i$ their sum is Gaussian, $-\lambda\kappa_J + N_i\,\mu_J + \sqrt{N_i}\,\sigma_J\,\varepsilon'_{a,i}$, with $\varepsilon'$ correlated at the
  correlation of two asset Brownian motions. The note is observed once a year, so nothing is lost by not placing the jumps inside the year.
- Log-Euler scheme (`cev`): the scheme of section 5 on $X_a$, in `CEV_STEPS_PER_YEAR` equal steps a year, the volatility read at the start of the step,

$$
X_{a,n+1} = X_{a,n} - \tfrac12\,\sigma_{a,n}^2\,\Delta t + \sigma_{a,n}\sqrt{\Delta t}\;\varepsilon_{a,n},\qquad \sigma_{a,n} = \sigma_{\mathrm{loc}}(X_{a,n}).
$$

  Given its start a step is exactly log-normal, so the forward holds step by step whatever the skew. The law is exact for $\beta = 1$ and carries otherwise a discretisation error that shrinks with the step and grows with the volatility and with
  the steepness of the skew.

Antithetic variates are those of section 5: the second half of the paths uses the negated normals of the first, and the draws that are not Gaussian (the jump counts, the path of the chain) are shared by the two halves. Every Monte Carlo
estimate of a price or of a path statistic below is computed, with its standard error, on the antithetic pair averages. A fixed generator seed, shapes and step count give the same paths, so a bump or a solve runs on common random numbers.

Checks of the laws. Each sampler is tested against an independent reference, with fixed seeds and tolerances of a few standard errors (`tests/test_teacher_merton.py`, `tests/test_teacher_regime.py`, `tests/test_teacher_heston.py`,
`tests/test_teacher_cev.py`, `tests/test_teacher_crosschecks.py`): the forward of each asset; single-asset European prices against the Poisson-weighted Black series for `merton` (`merton_put_series`), against the exact Gaussian mixture over the
number of crisis months for `regime` (`crisis_month_distribution`), against the COS prices of section 13 for `heston` and those of the Bates characteristic function for `bates`, and against the numpy engine of section 5 on a tabulated local
volatility for `cev`; the torch QE step against the numpy one on identical inputs; `bates` without jumps against the Heston sampler, bit for bit. On the `bs` teacher the generic designs, labels and Monte Carlo legs return the arrays of the
published pipeline bit for bit, a variance estimate that rounding leaves below zero apart, which is returned as zero (`tests/test_teachers_core.py`).

Checks written with the numbers. Each run of `scripts/train_teachers.py` writes three checks beside the accuracy of a network (`teachers.<name>` in the metrics):

- Black-Scholes limit (`nested_bs_check`). Every teacher has a map `bs_limit` to rows at which its law is exactly the Black-Scholes one (`merton`: $\lambda = 0$; `heston`: $\nu = 0$, $\rho_{sv} = 0$ and $v_0 = v_\infty$; `bates`: both; `cev`:
  $\beta = 1$; `regime`: $g = 1$ and $\rho_1 = \rho_0$). Its legs there are compared with those of the `bs` teacher at the same Black-Scholes points. The two runs use different seeds, so the difference of a leg is read in combined standard
  errors, $z = (\hat A - \hat A_{\mathrm{BS}})/\sqrt{\mathrm{SE}(\hat A)^2 + \mathrm{SE}(\hat A_{\mathrm{BS}})^2}$, and the same for $K$.
- Convergence of the scheme (`scheme_check`; `heston`, `bates`, `cev`). No standard error covers a discretisation error. At the base anchor and at stress points of the domain (`SCHEME_STRESS`), the note and single-asset digitals and puts at the
  levels the note looks at are simulated at several step counts, multiples of the teacher's own, each (point, step count) on its own seed; a difference to the finest grid carries the two standard errors. The finest grid is a reference, not the
  limit: the fair coupons of a table are fitted by weighted least squares, weights $1/\mathrm{SE}^2$, to

$$
\hat c(n) = c_\infty + \frac{b_1}{n} + \frac{b_2}{n^2},\qquad n\ \text{the steps per year},
$$

  (`scheme_limit`, up to the power `EXTRAPOLATION_ORDER` of $1/n$), which gives the bias of the teacher's own grid and the bias the reference itself keeps, each with a standard error, and a $\chi^2$ against its degrees of freedom that says
  whether the table follows the model: a model of the discretisation error, not a theorem. The shares of path-steps in the special branches of a scheme are reported beside it (`cev`: outside the window, at the cap; QE: exponential branch, steps
  without the exact martingale correction); they do not measure the error, which arises where the volatility moves within a step.
- float32 against float64 (`test_set.dtype_check`). The test labels of a teacher are simulated in float32 on MPS when it is available, the antithetic pair averages being summed in float64 on the CPU, whereas the Black-Scholes test set is
  float64 on the CPU. The first test points are therefore simulated again on the CPU in float64 and in float32 on the same random numbers (drawn in float64 and cast, `float64_draws`): the difference of the legs is the effect of the arithmetic
  alone. When the test set was simulated on MPS, its own legs at these points, on other random numbers, are compared with the float64 ones in combined standard errors.

Accuracy is then measured as for the Black-Scholes network (noise-adjusted RMSE of `error_stats`), on the whole domain, on its interior and on its boundary (an input within `BOUNDARY_FRACTION` of its range from an edge), and apart on points
outside the domain, some of them beyond the training box, where the network was never trained. The speed is compared at equal precision: one price by the network against the teacher's Monte Carlo at the path count whose standard error equals
the noise-adjusted price error of the network (`matched_paths` of `scripts/train_surrogate.py`).

### Real-data anchors

Entry point `scripts/run_teacher_anchors.py` (`teacher_anchors.json`). Each teacher is tied to data of the repository through the parameters that make it what it is; the level and the correlation of a comparison come from its scenario, not
from these fits (next sub-section). Nothing here calibrates three real stocks: the repository holds no single-stock option data.

Eurex quotes (`eurex_fit`; `autocall.market.jumps`). On the out-of-the-money quotes that the Heston fit of section 13 selects (expiries between `T_MIN_CALIBRATION` and `T_MAX_CALIBRATION`), four models are set side by side: one flat volatility
(`flat_vol_fit`), Merton (`calibrate_merton`), Bates (`calibrate_bates`) and Heston, whose parameters are re-read from `model_risk.json` and not refitted (the RMSE recomputed here is compared with the published one,
`eurex_fit.heston.reproduces_model_risk`). On the forward the jumps multiply the characteristic function of $Y_T = \ln(F_T/F_0)$, the Black one for Merton and the Heston one for Bates, by

$$
\exp\Big(\lambda T\,\big(e^{\,iu\mu_J - \sigma_J^2u^2/2} - 1 - iu\,\kappa_J\big)\Big)
$$

(`jump_cf_factor`), and the prices are the COS expansion of section 13 for any characteristic function (`cos_put_prices`, same term count and truncation rule). The Merton prices are checked without Fourier inversion against the
Poisson-weighted Black series: given $n$ jumps before $T$ the forward is log-normal with mean $f_n = e^{-\lambda\kappa_JT + n(\mu_J + \sigma_J^2/2)}$ and log-variance $s_n^2 = \sigma^2T + n\,\sigma_J^2$, so the put is
$\sum_n \mathbb P(N_T = n)\,\mathrm{Black}(f_n, K/F, s_n)$ (`merton_put_series`). The fits use the objective of `calibrate_heston`: the residual of a quote is the model price minus the market price over the Black-76 vega, the implied-vol error to
first order, minimised by bounded least squares from fixed starts, the start with the lowest objective being kept. The quality of a fit is its RMSE in vol points on exact implied vols, overall, by expiry and by log-moneyness bucket
(`bucket_rmse`, edges `MONEYNESS_EDGES`: the deep left wing is a bucket of its own).

Local volatility (`cev_anchor`). The elasticity $\beta$ and the local volatility $\sigma$ at the forward are such that the single-asset `cev` teacher, on its own time grid, has the at-the-money implied volatility and the skew of the calibrated
surface at the maturity `CEV_MATURITY`, the skew being the implied volatility at the lower strike of `SKEW_MONEYNESS` minus that at the upper one. Two equations in two unknowns are solved on one set of normals by a nested safeguarded secant
(`safeguarded_secant`: $\sigma$ for the at-the-money volatility inside, $\beta$ for the skew outside). On that sample the targets are met to the tolerance of the solver; the standard errors of $(\sigma, \beta)$ are Monte Carlo errors by the delta
method, $\mathrm{Cov}(\sigma, \beta) = D^{-1}\,\mathrm{Cov}(\text{atm}, \text{skew})\,D^{-\top}$ with $D$ the Jacobian of the two targets in $(\sigma, \beta)$, by central differences on the same normals, and the two targets are measured again on
independent normals. The comparison takes $\beta$ only.

Regimes (`regimes`; `autocall.analysis.regimes`). The monthly log-returns of the equal-weight basket of the three stocks of `BASKET` (daily closes cut at the valuation date) are fitted by a two-state Gaussian hidden Markov model, by EM (the Baum-Welch recursions, Baum et al. 1970) from a
fixed set of starts, the best likelihood being kept and the more volatile state being the crisis (`fit_two_state_hmm`). The chain gives the share of months in crisis, its stationary probability $p_{01}/(p_{01} + 1 - p_{11})$, and the mean length
of a crisis, $1/(1 - p_{11})$: the inverse of the map of the teacher. A month is classified in crisis when its smoothed crisis probability exceeds `CRISIS_THRESHOLD`, and the volatility ratio $g$ and the correlation gap (crisis minus calm) are
read on the daily log-returns of the stocks in the months of each class (`regime_statistics`). These are historical estimates: they enter a pricing model with the drift replaced by $r - q$, and regime risk is not priced.

What is not identified, and how it is reported. The metrics name what the data do not pin down instead of hiding it:

- A calibration bound is an assumption. A fitted parameter that ends within `BOUND_TOLERANCE` of a bound is listed in `at_bounds`: it is set by the bound, not by the quotes. The expiries of the window, none of them short, constrain the jump
  block of a Bates fit weakly once the variance is stochastic: frequent small jumps add up to a second diffusion that the quotes cannot tell from the first, and the least squares can run the intensity to its cap, itself an assumption. The
  outcome of every start is kept (`starts`), so the basins reached can be read.
- A column of an anchor that sits on a hard limit of its teacher, where the model stops being defined, is listed in `anchors_on_hard_limits` and named in the assumptions of the file; it is reported, never moved.
- The crisis share, the mean crisis length and the ratio of monthly standard deviations carry a parametric-bootstrap error (`bootstrap_two_state_hmm`: series simulated from the fitted chain and refitted; a refit that did not converge, has a
  state on its standard-deviation floor or never saw a state end is counted and left out). It is a sampling error under the fitted model and says nothing of the error of the model. The mean crisis length, one over the probability of leaving
  a crisis, is skewed to the right when that probability is small: its quantiles are published beside its standard error.
- The volatility ratio and the correlation gap carry no standard error. A month put in the wrong class mixes the two groups, which pulls the ratio towards one and the gap towards zero under the two-state model itself;
  `classification_bias_check` measures that attenuation on histories simulated from the fitted chain and the readings, where both are known, and no correction is applied.
- A two-state fit is not an estimate in three cases, read in this order (`require_usable_fit` of the script): it did not converge; a state has collapsed on its standard-deviation floor; a state is never left, so that its mean length is not
  finite (the message names the state and its key under `hmm`, `crisis_months` or `calm_months`). The run then stops and nothing is written. A mean length that is finite but longer than the series is not caught there: the bootstrap refuses a
  chain that stays in a state for longer than the series on average (`bootstrap_two_state_hmm`), which stops the run in the same way.
- One elasticity serves every maturity and strike, although it is anchored on three points of one maturity. Away from them the model extrapolates: the anchored smile is set against the surface where the surface is quoted at that maturity, and
  left without a surface value elsewhere, with the reason (`cev_anchor.smile`, `surface_quoted_range`). The shares of the simulated time spent outside the window and at the cap are published with it.
- Tail statistics of the basket (`tail_statistics`): the shares of rolling windows whose worst-of performance ends below a level are frequencies over overlapping windows, published with the number of independent windows, and a correlation
  conditional on bad days is read against its Gaussian benchmark.

### Matching rules

Module `autocall.surrogate.teachers.anchors`. A scenario is a Black-Scholes point $(\sigma_{\mathrm{BS}}, \rho_{\mathrm{BS}}, r, q, H_p, T)$ (`SCENARIOS`: the base point of the published surrogate and one input moved at a time). Each teacher takes it
through a closed-form map $s \mapsto \vartheta(s)$ from a level $s$, a volatility, to its features (`match`); $r$, $q$, $H_p$ and $T$ are copied, and the other parameters are those of the anchors (`ModelParameters`). With
$J_2 = \lambda(\mu_J^2 + \sigma_J^2)$ the jump variance, $M = \lambda\mu_J^2$ the squared mean jump, $\varrho$ the correlation between the index and its variance in the Eurex fit, $d$ the correlation gap of the regimes and
$\omega = p\,g^2/(1 - p + p\,g^2)$ the share of the variance spent in crisis:

| Teacher | Level | Correlation |
|---|---|---|
| `bs` | $\sigma = s$ | $\rho = \rho_{\mathrm{BS}}$ |
| `merton` | $\sigma^2 = s^2 - J_2$ | $\rho = (\rho_{\mathrm{BS}}\,s^2 - M)/(s^2 - M)$ |
| `heston` | $v_0 = v_\infty = s^2$ | $\bar\rho = \rho_{\mathrm{BS}}$, then $\rho_{sv} = \varrho\sqrt{\bar\rho}$ and $\rho_B = \bar\rho\,(1 - \varrho^2)/(1 - \bar\rho\,\varrho^2)$ |
| `bates` | $v_0 = v_\infty = s^2 - J_2$ | $\bar\rho = (\rho_{\mathrm{BS}}\,s^2 - M)/(s^2 - M)$, then $\rho_{sv}$ and $\rho_B$ as for `heston` |
| `cev` | $\sigma = s$ | $\rho$ solved (below) |
| `regime` | $\sigma_0 = s/\sqrt{1 - p + p\,g^2}$ | $\rho_0 = \rho_{\mathrm{BS}} - d\,\omega$ and $\rho_1 = \rho_{\mathrm{BS}} + d\,(1 - \omega)$ |

What the map equalises. First the expected realised variance of the log-price per year, a jump $J$ counted as $J^2$ (the convention of a variance swap), which is $s^2$ in closed form for every teacher but `cev`: for `heston` because the
variance starts at its long-run level, for `regime` because the chain starts from its stationary law, so that $\sigma_0^2\,(1 - p + p\,g^2)$ is the variance of every year. Then the realised correlation, the expected realised covariance of the
log-returns of two stocks over the expected realised variance of one, which is $\rho_{\mathrm{BS}}$. In `merton` and `bates` the jump dates are common, so the squared mean jump $M$ is variance the stocks share whatever the correlation of the
Gaussian shocks: hence $M$ in the two formulas, and a correlation of the shocks below $\rho_{\mathrm{BS}}$. In `regime` a crisis weighs in the realised correlation by its share of the variance, not of the months. The leverage of `heston` and
`bates` is an assumption: the variance factor, one for the three stocks, is taken to be correlated with them only through their common market factor. A stock whose Brownian motion has the correlation $\bar\rho$ with another one loads
$\sqrt{\bar\rho}$ on that factor, so its leverage is the index leverage times $\sqrt{\bar\rho}$, and the part of its Brownian motion independent of the variance keeps the pairwise correlation $\rho_B$ of the table, for which
$\rho_{sv}^2 + (1 - \rho_{sv}^2)\,\rho_B = \bar\rho$. The mean reversion and the normalised vol of vol are those of the index fit.

The level under the two rules (`RULES`). A model with a skew or a tail spreads a given variance unevenly over the strikes, so holding the average variance fixed does not hold the at-the-money volatility fixed, and the size and even the sign of
a gap to Black-Scholes depend on which is held. The comparison is therefore run under both rules, and one alone would mislead:

- "variance", the primary rule (anchors under `scenarios`, comparison under `comparison`): equal average variance. $s = \sigma_{\mathrm{BS}}$ for every teacher but `cev`, whose variance depends on where the paths go and has no closed form: its $s$
  solves $-2\,\mathbb E[\ln(S_T/F_T)]/T = \sigma_{\mathrm{BS}}^2$. The left side, the log-contract variance, is the exact expected realised variance of its scheme, each log-Euler step having the conditional mean $-\tfrac12\sigma_{a,n}^2\,\Delta t$.
- "atm" (`scenarios_atm`, `comparison_atm`): equal at-the-money volatility. $s$ solves $\sigma_{\mathrm{imp}}\big(\vartheta(s)\big) = \sigma_{\mathrm{BS}}$, with $\sigma_{\mathrm{imp}}$ the Black implied volatility of the single-asset put struck at the
  forward, at the maturity of the scenario (`bs`: $s = \sigma_{\mathrm{BS}}$ in closed form).

A level without a closed form is solved by Monte Carlo on the teacher's own sampler (`solve_level`, `smile_statistics`): on the CPU in float64, each quantity averaged over the three assets and then over the antithetic pair, with the mean of
$S_T/F_T - 1$ as a control variate, and the same seed at every evaluation, so that the statistic is a deterministic function of the level. Brent's bracketing method runs over `LEVEL_BRACKET` times $\sigma_{\mathrm{BS}}$ (`find_level`), and the
standard error of the level is the delta-method one, $\mathrm{SE}(s) = \mathrm{SE}(\text{statistic})/|\partial_s\,\text{statistic}|$, the slope being a finite difference on the same random numbers. Every anchor records its level, that standard
error, and its single-asset smile at the maturity measured on the same kind of sample: the at-the-money volatility, the volatility at the strike equal to the barrier times the forward and the log-contract variance, each with its standard error.

The realised correlation of `cev`. Its closed-form map leaves one input open, the correlation $\rho$ of its Brownian motions (the shock correlation), which is not its realised correlation: the three local volatilities differ along a path. Under
the scheme, with $\sigma_{a,n}$ the local volatility of stock $a$ at the start of step $n$ and the sums taken over the steps of the $T$ years,

$$
R(\rho) = \rho\;\frac{\mathbb E\big[\tfrac13\sum_{a < b}\sum_n \sigma_{a,n}\,\sigma_{b,n}\big]}{\mathbb E\big[\tfrac13\sum_a\sum_n \sigma_{a,n}^2\big]} .
$$

A product is at most the mean of the two squares, so the ratio is at most one and the realised correlation is closer to zero than $\rho$, with equality when the three volatilities coincide ($\beta = 1$, or $\rho = 1$). The denominator, times
$\Delta t/T$, is the log-contract variance of the level rule. The realised variance and the realised covariance are those of the Gaussian parts of the steps: path by path, $\sum_n \sigma_{a,n}^2\,\Delta t$ averaged over the three stocks and
$\rho\sum_n \sigma_{a,n}\,\sigma_{b,n}\,\Delta t$ averaged over the three pairs (`realised_moments`). The squared drifts of the steps, each of second order in $\Delta t$, are left out, which is the quadratic-variation convention the closed forms of the
other teachers use; a correlation measured on the whole step log-returns of the scheme would be slightly higher, since the squared drifts add nearly the same amount to both sums (a consequence of the definitions, not a published measure). The shock correlation solves $R(\rho) = \rho_{\mathrm{BS}}$ (`solve_shock_correlation`). $R$ is measured on the teacher's own paths:
`realised_moments` returns the two step sums path by path, on the recursion of the sampler, and `realised_correlation` the ratio of their means, with the standard error of a ratio of means by the delta method. One seed, which no level solve
uses, serves every evaluation (common random numbers), and Brent's method runs over $[\rho_{\mathrm{BS}}, 1]$ (`find_shock_correlation`): for a positive $\rho_{\mathrm{BS}}$ a solution exists there, since
$R(\rho_{\mathrm{BS}}) \le \rho_{\mathrm{BS}}$ and $R(1) = 1$; $\rho_{\mathrm{BS}} = 0$ and $\rho_{\mathrm{BS}} = 1$ are closed forms. The solution carries a standard error by the delta method, as a level does: that of the realised correlation over
the size of its slope in $\rho$. The level and the correlation depend on each other, so for one scenario and one rule they are solved in sequence: the level at $\rho_{\mathrm{BS}}$, the shock correlation at that level, the level again at the
solved correlation. The level rule then holds exactly on the sample of the entry. An entry publishes its shock correlation and its realised correlation, each with its standard error (`correlation_solve`, null for the teachers whose
correlation is a closed form). That realised correlation is measured at the final features on the random numbers the shock correlation was solved on: it sits on $\rho_{\mathrm{BS}}$ up to what the tolerance of the root finder and the move of
the level between its two solves are worth, so its distance to $\rho_{\mathrm{BS}}$ is no check of the rule. Its standard error is the error of the rule: on paths no solve has seen, the realised correlation of the anchor is
$\rho_{\mathrm{BS}}$ within that error and the error of those paths.

A rule that cannot be met is never clipped silently: a jump variance above $s^2$, a correlation outside the range of an equal pairwise correlation of three assets (`CORRELATION_LIMITS`), $\bar\rho$ below zero, no solution in the bracket of a
root finder. The nearest valid value is used and a sentence is recorded with the anchor (`rule_breaches`). Whether an anchor lies inside the domain of its teacher, where its network was trained and tested, is another check (`domain_check`).

### Error accounting of the comparison

For each rule, each scenario and each teacher, `scripts/train_teachers.py` runs one precise Monte Carlo at the anchor (`path_diagnostics`): the legs $\hat A$ and $\hat K$ with the covariance of their estimators, the fair coupon
$\hat c = (P^\ast - \hat A)/\hat K$ at `TARGET_PRICE`, and where the note ends (the probability that it ends at each date, the knock-in probability, the mean worst-of performance given knock-in, a ratio of two means, and the expected life).
These runs are in single precision on the GPU when the machine has one (`comparison.device`, `comparison.dtype`); what the precision and the device change is measured on the test set of each teacher (`test_set.dtype_check`).
The error of the coupon is the delta-method one of section 6, written on the covariance of the two legs:

$$
\mathrm{SE}(\hat c)^2 = \frac{\mathrm{Var}(\hat A) + \hat c^2\,\mathrm{Var}(\hat K) + 2\,\hat c\,\mathrm{Cov}(\hat A, \hat K)}{\hat K^2} .
$$

Independent runs and quadrature. Every entry has its own seed: no two entries share their paths, the two rules included (the Black-Scholes anchor is the same point under both rules and is simulated once for each; the only runs that share a
seed are those an entry adds for its own solved inputs, by design: below). A gap to Black-Scholes is therefore the difference of two independent estimates, unlike the paired differences of sections 6 and 7, and its standard error is the
quadrature of the two: for an estimated quantity $y$,

$$
\mathrm{SE}\big(\hat y - \hat y_{\mathrm{BS}}\big) = \sqrt{\mathrm{SE}(\hat y)^2 + \mathrm{SE}(\hat y_{\mathrm{BS}})^2} .
$$

The price of the note that pays the Black-Scholes fair coupon, $\hat A + \hat c_{\mathrm{BS}}\,\hat K$, has a standard error that takes $\hat c_{\mathrm{BS}}$ as given; its gap to the target also carries the error of that coupon, which enters through
$\hat K$: the variance $(\hat K/\hat K_{\mathrm{BS}})^2\,\mathrm{Var}\big(\hat A_{\mathrm{BS}} + \hat c_{\mathrm{BS}}\,\hat K_{\mathrm{BS}}\big)$ is added.

The error the solved inputs carry. An anchor is priced as given, but some of its inputs are Monte Carlo estimates themselves. An input is a solved one when its standard error is positive: a level (every teacher but `bs` under "atm", `cev` under
"variance") or the shock correlation of `cev`; an input in closed form, or one whose solve breached and has no standard error, is priced as given. For each solved input $\zeta$ of an entry the anchor is priced twice more, $\zeta$ moved down and
up by a bump $h$ and the other input held: $h$ is relative for a level (`LEVEL_BUMP` times the level) and absolute for the correlation (`SHOCK_CORRELATION_BUMP`), and the moved anchor is the point the map gives there (`input_moves`). The two
runs take the seed, the path count, the device and the dtype of the entry, hence its random numbers, and the slope of every estimated quantity $y$ in that input is the central difference on common random numbers (`input_slopes`):

$$
\widehat{\partial_\zeta y} = \frac{\hat y(\zeta + h) - \hat y(\zeta - h)}{2h},\qquad \mathrm{SE}_{\mathrm{tot}}(\hat y)^2 = \mathrm{SE}(\hat y)^2 + \sum_\zeta \Big(\widehat{\partial_\zeta y}\;\mathrm{SE}(\zeta)\Big)^2 .
$$

The error an input carries is the size of the slope times the standard error of the input, and the parts add in quadrature with the Monte Carlo error because the anchors and the comparison use different seeds. A gap to Black-Scholes carries
the parts of its own entry: the Black-Scholes anchor has no solved input. Beside every standard error of the run of an entry, those of its gaps included, a sibling key holds this total: `_se` becomes `_se_total` and the unit `_bp` stays last
(`total_key`: `fair_coupon_se_total` beside `fair_coupon_se`, `coupon_gap_to_bs_se_total_bp` beside `coupon_gap_to_bs_se_bp`). The Monte Carlo keys keep their names and their values, and the two are equal for an entry without a solved input.
The block `solved_inputs` of an entry holds, for each input, its value and its standard error (`value`, `se`), the size of a move (`bump`), the kind of difference and the two values of the input it is taken between (`difference`, `one_sided`,
`between`), the moves refused and why (`refused`), and the slope and the error part of every estimated quantity (`slopes`, `se_parts`). A comparison records the size of the moves (`solved_input_bumps`), the number of moved runs and their
duration (`moved_runs`, `seconds_of_moved_runs`) and the slopes that are not central differences (`differences_not_central`).

A move is never clipped. One that leaves the bracket of its solve or the hard limits of the teacher, that the map refuses, or that changes the number of breaches of the anchor is refused: the slope is then a one-sided difference, between the
anchor and the one moved anchor that is left, recorded as such and listed in `differences_not_central`. When both moves are refused the input has no slope (listed there too), and every total of the entry is null. The moves are taken around the
point the map gives at the recorded level and shock correlation of the entry: before its long stages the script simulates every moved anchor with a few paths and refuses an entry with a solved input whose features are not that point
(`preflight`). The summary cells of a fair coupon, of a coupon gap, of a knock-in probability and of a loss given knock-in, the error bars of the coupon-gap figure and of the tail figure, and the comparison table, where each Monte Carlo
standard error is followed by its total, read the totals.

What no standard error covers: the discretisation error of a time-stepping teacher, which sits in its prices, in its solved inputs and in its gaps (`scheme_check` is read beside them); the error of the model parameters behind the anchors
(the fits, and the regime estimates, whose bootstrap error is published but not propagated); and the propagation itself, which is of first order, a slope taken as exact and the errors of two inputs treated as independent.

### Assumptions and limits of the teachers

- Stylised stocks. The three assets of a teacher share every parameter, and no teacher is calibrated stock by stock. The Merton, Heston and Bates parameters are fitted to index options and given to stylised stocks: an index skew is steeper
  than a single-stock skew, the leverage is carried over by the assumption above, and the correlation between the stocks is an input of the scenarios, not a calibrated quantity.
- Common jump dates. A jump hits the three stocks on the same day, with sizes correlated like the Brownian motions; there is no idiosyncratic jump. Constant intensity, Gaussian log sizes.
- One variance factor. The three diffusive volatilities of `heston` and `bates` are equal at every date: no idiosyncratic volatility factor.
- A local volatility of one shape. `cev` has one elasticity for every maturity and strike, a volatility frozen outside the window, and no volatility factor of its own.
- Historical regimes under the pricing measure. The regime parameters are real-world estimates, on one history of the basket whose months and crisis spells are counted with them (`regimes.sample`, `regimes.classification`); within a state
  the returns are Gaussian, a month is wholly calm or wholly in crisis, and no return jumps when the state changes.
- Time stepping. `heston`, `bates` and `cev` carry a discretisation error in their labels, their test sets, their anchors and the comparison, all at the teacher's own step count; it is measured against finer grids, not removed.
- Networks. One network per teacher with the architecture and the optimiser settings of the published one: no search over them, no Greeks, no differential labels. A teacher with more inputs has fewer interior test points, and its accuracy
  outside the domain is measured apart, not assumed. Its test labels are float32 where MPS is available; the check above sizes what that changes.
- What the comparison says. It sets six models side by side at a matched level and a matched realised correlation, under two conventions for the level, on a stylised worst-of family: it shows what the Black-Scholes teacher misses when one
  ingredient is added, not which model is right, and its gaps are not corrections to the local-volatility price of the reference note.
- Not refreshed. The two scripts are run by hand: their metrics describe the valuation date and the fits of the run that wrote them (`valuation_date` of `teacher_anchors.json`), not the latest published date.

## 12. Crank-Nicolson PDE on $x = \ln(S/F)$ with memory states

Module: `autocall.pde` (`autocall.pde.solver`: `price_pde`, `greeks_pde`, `apply_observation`, `PDEGrid`).

A deterministic second pricer of the same note under the same local volatility. The state is $x = \ln(S_\tau/F(\tau))$ and $Y = e^x$ is a driftless martingale. Between observation dates the present value $V(x,\tau)$ of each leg satisfies the backward equation without a discount term (the cash flows are already present-valued at their dates):

$$
\partial_\tau V + \tfrac12\,\sigma_{\mathrm{LV}}^2(x,\tau)\,\big(\partial_{xx}V - \partial_x V\big) = 0 .
$$

At observation $i$ (discount factor $D_i$ of its date) the legs jump. With memory the note carries a state $\mathsf m$, the number of coupon periods missed so far, and one value column per state; with $c = \mathbf 1[P \ge H_c]$ and $a = \mathbf 1[P \ge B_i]$, $P = e^x F(\tau_i)/S_0$ (this is `apply_observation`):

$$
\begin{aligned}
A^{\mathsf m}_{\text{before}} &= D_i\,a + c\,(1-a)\,A^{0}_{\text{after}} + (1-c)(1-a)\,A^{\mathsf m+1}_{\text{after}},\\
K^{\mathsf m}_{\text{before}} &= \tfrac{D_i}{N_y}\,c\,(1+\mathsf m) + c\,(1-a)\,K^{0}_{\text{after}} + (1-c)(1-a)\,K^{\mathsf m+1}_{\text{after}},
\end{aligned}
$$

and at maturity $A = D_{n-1}\big(\mathbf 1[P \ge H_p] + P\,\mathbf 1[P < H_p]\big)$ with the same coupon term. Price $= A + cK$ as in section 1; the coupon solve is the algebra of section 6 without sampling noise.

Scheme: central differences in $x$ on a uniform grid (`PDEGrid`), the $\theta = \tfrac12$ (Crank-Nicolson) time scheme with the local vol read at the middle of each step, a Rannacher start (Rannacher 1984: a few implicit Euler half steps after each observation date and after the maturity payoff, which removes the oscillations that a non-smooth payoff excites in
Crank-Nicolson), boundary rows frozen at their value just after the last observation, and indicators and the payoff replaced by their cell averages over $[x_j - h/2,\,x_j + h/2]$ (exact integrals of the indicator and of the performance below the barrier), which keeps second-order convergence with discontinuities. All memory columns of both legs are right-hand sides of one banded
solve. Off the nodes the value is interpolated by local cubic Lagrange interpolation. The domain truncation and the grid error are measured by moving the domain and refining the grid (`scripts/run_pde.py`); with the clock `tau` shifted by the age of a note the same solver values a seasoned note.

## 13. Heston and stochastic local volatility with particle leverage

Modules: `autocall.market.heston` (characteristic function, COS pricer, calibration), `autocall.mc.slv` (leverage calibration, paths, repricing checks).

Heston. On the forward, $dF/F = \sqrt v\,dW_1$, $dv = \kappa(\vartheta - v)\,dt + \xi\sqrt v\,dW_2$, $d\langle W_1, W_2\rangle = \rho\,dt$ (`HestonParams`: $\kappa$, $\vartheta$, $\xi$, $\rho$, $v_0$). The characteristic function of $Y_T = \ln(F_T/F_0)$, $\phi(u) = \mathbb E[e^{iuY_T}]$, is written in the "little trap" form (Albrecher et al. 2007) and priced
by the COS expansion (Fang and Oosterlee 2008) with the truncation range from the first two cumulants; puts are expanded and calls follow from put-call parity. The calibration (`calibrate_heston`) minimises the vega-weighted price residuals of the filtered Eurex quotes, $\big(P_{\mathrm{model}} - P_{\mathrm{market}}\big)/\mathcal V^{\mathrm{Black76}}$, i.e. the implied-vol error to first order; the Feller ratio is
$2\kappa\vartheta/\xi^2$.

Stochastic local volatility. With a normalised variance factor of long-run mean one, $\kappa$, $\rho$ and $\xi = \xi_{\mathrm{Heston}}/\sqrt{\vartheta_{\mathrm{Heston}}}$ taken from a Heston calibration (`VarianceFactor.from_heston`),

$$
dX = -\tfrac12\,L(t,X)^2\,V\,dt + L(t,X)\sqrt V\,dW_1,\qquad dV = \kappa(1 - V)\,dt + \eta\,\xi\sqrt V\,dW_2,\qquad V_0 = 1,
$$

with $X = \ln(S/F)$ as in section 5 and a mixing fraction $\eta \in [0,1]$ that scales the vol of vol ($\eta = 0$ is the local-vol model). The leverage function that makes every $\eta$ reproduce the vanilla surface is Gyöngy's: 

$$
L(t,x)^2 = \frac{\sigma_{\mathrm{LV}}(x,t)^2}{\mathbb E\,[\,V_t \mid X_t = x\,]} .
$$

The conditional expectation is estimated at each time step by the particle method (Guyon and Henry-Labordère 2012): the particles follow the SLV dynamics with the leverage already calibrated up to the step, $\mathbb E[V\mid X=x]$ is a local-linear Gaussian-kernel regression on the particles (`conditional_mean`) with a bandwidth rule on the scale of the target marginal, shrunk towards $\mathbb E[V]$
where the particles are scarce, and $L$ is stored on the local-vol table grid at the start of every Euler step. The instantaneous volatility $L\sqrt{V}$ at the start of a step is capped at the local-vol cap (an assumption, in the calibration and the pricing pass alike): under the
scheme below the cap lowers that path's leverage for the step, $L \leftarrow \sigma_{\mathrm{cap}}/\sqrt{V_n}$, and the share of path-steps where it binds is reported.

Variance scheme (`DEFAULT_SCHEME`, "qe"): Andersen's quadratic-exponential scheme with martingale correction (Andersen 2008; the formulas below are derived from the exact conditional moments instead of being copied from the paper, so its
equation numbers are not cited; `autocall.mc.slv` restates them next to the code). With $e = e^{-\kappa\Delta t}$ and $\epsilon = \eta\xi$, the exact conditional moments of the normalised CIR step are
$\bar V = 1 + (V_n - 1)\,e$ and $s^2 = V_n\,\epsilon^2 e(1-e)/\kappa + \epsilon^2 (1-e)^2/(2\kappa)$; with $\psi = s^2/\bar V^2$ the quadratic branch ($\psi \le \psi_c$, `PSI_C`) draws $V_{n+1} = a\,(b + Z_V)^2$ with
$b^2 = 2/\psi - 1 + \sqrt{2/\psi}\sqrt{2/\psi - 1}$ and $a = \bar V/(1+b^2)$, and the exponential branch ($\psi > \psi_c$) a mass $p = (\psi-1)/(\psi+1)$ at zero plus an exponential of rate
$\beta = (1-p)/\bar V$, sampled by inversion; both match $\bar V$ and $s^2$ exactly and keep $V \ge 0$. The log step freezes the leverage over the step and discretises the integrated variance
centrally, $\int V\,dt \approx \Delta t\,(\gamma_1 V_n + \gamma_2 V_{n+1})$ with $\gamma_1 = \gamma_2 = \tfrac12$ (`GAMMA1`, `GAMMA2`), and uses the exact CIR identity for $\int\sqrt V\,dW_2$:

$$
X_{n+1} = X_n + K_0^\ast + K_1 V_n + K_2 V_{n+1} + \sqrt{K_3 V_n + K_4 V_{n+1}}\;Z_X,
$$

$$
K_{1,2} = \gamma_{1,2}\,\Delta t\,\Big(\frac{\kappa\rho L}{\epsilon} - \frac{L^2}{2}\Big) \mp \frac{\rho L}{\epsilon},\qquad K_{3,4} = \gamma_{1,2}\,\Delta t\,(1-\rho^2)\,L^2,\qquad K_0^\ast = -\ln M - \big(K_1 + \tfrac12 K_3\big)\,V_n,
$$

with $M = \mathbb E[e^{A V_{n+1}}\mid V_n]$, $A = K_2 + \tfrac12 K_4$, so that $\mathbb E[Y_{n+1}\mid X_n, V_n] = Y_n$ exactly, as in the local-vol engine. In closed form
$M = e^{A b^2 a/(1-2Aa)}/\sqrt{1-2Aa}$ in the quadratic branch (it needs $2Aa < 1$) and $M = p + \beta(1-p)/(\beta - A)$ in the exponential branch (it needs $A < \beta$); with $\rho < 0$ both
always hold. Where one fails ($\rho > 0$ and a large step) $\ln M$ is replaced by its Gaussian value $A\bar V + \tfrac12 A^2 s^2$ and the path-steps are counted. The normals are
$Z_V = \rho Z_1 + \sqrt{1-\rho^2}\,Z_\perp$ for the variance and $Z_X = \sqrt{1-\rho^2}\,Z_1 - \rho Z_\perp$ for the log step, independent of $Z_V$, so the shock of $X$ is $L\sqrt{V\Delta t}\,Z_1$ to first
order. `tests/test_slv.py` and `tests/test_heston.py` check the moments against the non-central chi-square law, the correction against quadrature, the log step against the $K$ form, and
Heston call prices against the characteristic function. The full-truncation Euler scheme (Lord, Koekkoek and van Dijk 2010: $V^+ = \max(V, 0)$ in the coefficients) is kept as the
alternative `"full_truncation"` (`SCHEMES`); it is biased at a low Feller ratio, which is why it is not the default.

The SLV paths use the normals of the local-vol engine for $W_1$ (and an independent stream for the orthogonal part of $W_2$, `PERP_STREAM_KEY`), so the same seed, `n_paths` and `batch_size` give common random numbers against local vol and across $\eta$. With $\eta = 0$ the
variance stays exactly one and $X$ follows the local-vol step operation for operation: $\eta = 0$ reproduces `simulate_local_vol` bit for bit. As $\eta \to 0$ the QE paths converge to the
local-vol paths but are not equal to them (the log step differs by a higher-order term of the discretisation); only $\eta = 0$ exactly is bitwise. The model is an extension for model-risk
work, not a second reference price.

Repricing gate. `digital_check`, `vanilla_check` and `strike_vanilla_check` compare SLV with local-vol paths on the same grid and the same $Z_1$, so the Euler bias both share cancels; each
point $j$ has an error $e_j$ (percentage points of probability for a digital, vol points for a vanilla), a paired standard error $\mathrm{SE}_j$ and a tolerance $\tau_j$ (`DIGITAL_TOL`,
`VOL_TOL`). The rule `GATE_V2_RULE` (`repricing_gate_v2`, written with its tests before the first run that used it) applies to each $\eta$'s run:

- a point is resolved when $\mathrm{SE}_j \le \tau_j/r$, $r$ = `GATE_V2_RESOLUTION`; an unresolved point neither passes nor fails, and is listed;
- with $m$ the number of resolved points of the run and $\alpha$ = `GATE_V2_FAMILY_ALPHA`, a resolved point fails when

$$
|e_j| > \tau_j + z_B\,\mathrm{SE}_j,\qquad z_B = \Phi^{-1}\!\Big(1 - \frac{\alpha}{2m}\Big)
$$

  (`bonferroni_z`: a two-sided family-wise level $\alpha$ over the run's resolved points);
- coverage: at every observation date the resolved points include the product's strikes (`GATE_V2_COVERAGE`, the levels of the reference note: digitals at its protection, coupon and trigger levels,
  out-of-the-money vanillas at its protection and trigger levels), otherwise the run fails for insufficient coverage;
- the coupon band over $\eta$ is quotable (`model_risk.json`: `band_bp.quotable`, `band_bp.rule`) when the run of every $\eta > 0$ passes and $\eta = 0$ equals local vol bit for bit.

The original rule (`summarize_checks`: a point passes when $|e_j| \le \max(\tau_j, k\,\mathrm{SE}_j)$, $k$ = `N_SE`, every point counting) is still computed and reported beside it; the
verdict is the v2 one.

## Point-in-time inputs

Not a method of its own: a rule every block follows. An analysis of valuation date $D$ computes each statistic $\theta$ of a processed series $(x_t)$ on $\{x_t : t \le D\}$ only,
whatever later rows a processed file already holds:

- realised volatilities and correlations of the variants and of the bank book: the closes are cut first (`autocall.analysis.sensitivity.cut_at`, the `until` argument of `realised_stats` and of
  `autocall.analysis.risk.realised_basket_inputs`), the returns are taken on the cut series, and a window start is derived from the last close of the cut series;
- the historical-terms proxy (`autocall.analysis.historical_terms.load_proxy_inputs`, `until`): the index, VSTOXX, ECB curve, SX5T and dividend-point series are cut at $D$, so a launch date's
  inputs are dated on or before it and on or before $D$;
- the hedging history (`autocall.analysis.hedging.cut_series`), the dividend schedule (`autocall.market.dividends.dividend_points_until`, `fexd_on`), the client's history
  (`autocall.analysis.client.history_inputs`), the PRIIPs return window (`autocall.analysis.priips.history_window`, which counts the rows after $D$ it ignores) and the benchmark (a pricing
  date after $D$ is not priced);
- the regimes and the tail statistics of the teacher anchors (`scripts/run_teacher_anchors.py`, run by hand): the basket closes are cut at $D$ by the same `cut_at` before the monthly returns of the basket are taken;
- not cut: the backtest (`autocall.backtest.backtest.run_backtest` runs every launch whose life ends by the last close on disk; it is an ex-post statistic of the history, at today's quote)
  and the calendar counts of the basket.

The refresh applies the same rule to the data it builds when it is given a date (`ops/README.md`, section 11): only rows dated $D$ or earlier enter `data/processed/`, and the archived Eurex
dates after $D$ are not calibrated.

## References

Each entry was checked against a record of the publication (the journal's or publisher's page, the DOI record, arXiv, RePEc, or the
author's own publication list), in October 2026 or, for Bates, Baum et al., Cox, Hamilton, Heston and Merton, in November 2026: authors, titles,
venues and years agree with it. Volumes, issues and pages are not given.

- Albrecher, Mayer, Schoutens, Tistaert (2007), The little Heston trap, Wilmott Magazine.
- Andersen (2008), Simple and efficient simulation of the Heston stochastic volatility model, Journal of Computational Finance.
- Bates (1996), Jumps and stochastic volatility: exchange rate processes implicit in Deutsche Mark options, Review of Financial Studies.
- Baum, Petrie, Soules, Weiss (1970), A maximization technique occurring in the statistical analysis of probabilistic functions of Markov chains, Annals of Mathematical Statistics.
- Cox (1996), The constant elasticity of variance option pricing model, Journal of Portfolio Management.
- Dupire (1994), Pricing with a smile, Risk.
- Durrleman (2010), From implied to spot volatilities, Finance and Stochastics.
- Fang, Oosterlee (2008), A novel pricing method for European options based on Fourier-cosine series expansions, SIAM Journal on Scientific Computing.
- Gatheral, Jacquier (2014), Arbitrage-free SVI volatility surfaces, Quantitative Finance.
- Guyon, Henry-Labordère (2012), Being particular about calibration, Risk.
- Gyöngy (1986), Mimicking the one-dimensional marginal distributions of processes having an Itô differential, Probability Theory and Related Fields.
- Hamilton (1989), A new approach to the economic analysis of nonstationary time series and the business cycle, Econometrica.
- Heston (1993), A closed-form solution for options with stochastic volatility with applications to bond and currency options, Review of Financial Studies.
- Huge, Savine (2020), Differential machine learning, arXiv.
- Kiefer, Vogelsang (2005), A new asymptotic theory for heteroskedasticity-autocorrelation robust tests, Econometric Theory.
- Lee (2004), The moment formula for implied volatility at extreme strikes, Mathematical Finance.
- Lord, Koekkoek, van Dijk (2010), A comparison of biased simulation schemes for stochastic volatility models, Quantitative Finance.
- Merton (1976), Option pricing when underlying stock returns are discontinuous, Journal of Financial Economics.
- Newey, West (1987), A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix, Econometrica.
- Rannacher (1984), Finite element solution of diffusion problems with irregular data, Numerische Mathematik.
