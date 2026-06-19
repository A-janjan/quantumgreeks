# Part 3: Evaluation, Testing, & Quantitative Criticism

This manual is written from the perspective of a Senior Quantitative Developer and Risk Manager. It explains how to evaluate and mathematically test the codebase, provides a rigorous critique of the models' real-world assumptions, and maps out how to upgrade this code for an institutional trading floor.

---

## 1. How to Evaluate & Test the Engine

To gain confidence in any financial software, you must stress-test its math, performance, and API endpoints.

### A. Run Automated Unit Tests (`pytest`)
We have written 5 core mathematical validation tests inside `tests/test_engine.py`:
1. **Black-Scholes Correctness**: Validates that analytical Call/Put prices and Greeks ($\Delta, \Gamma, \nu, \Theta, \rho$) match standard published academic values down to several decimal places.
2. **Binomial Tree Convergence**: Verifies that as the binomial steps ($N$) increase, the CRR tree option price, Delta, and Gamma converge to the analytical Black-Scholes values for European style contracts.
3. **American early-exercise Premium**: Verifies that an American Put is priced strictly higher than an identical European Put when the contract is in-the-money, proving the early-exercise selection boundary works.
4. **Implied Volatility Solver Accuracy**: Ensures that our Halley solver can accurately recover a known input volatility from an option price down to $10^{-5}$ error.
5. **Monte Carlo Statistical Bounds**: Verifies that the Monte Carlo simulation price falls within $3$ standard errors of the analytical Black-Scholes price (the $99.7\%$ statistical confidence interval).

Run these tests via the command line:
```bash
python3 -m pytest tests/test_engine.py -v
```

### B. Evaluate Execution Speed (Profiling)
To evaluate the **"Greeks 5ms"** performance budget, run the profile benchmark script:
```bash
python3 benchmark.py
```
This profiles execution speeds under massive parallel workloads (10,000 portfolio evaluations, 1,000 implied volatility solver searches, and 150-step JIT binomial trees).

---

## 2. Quantitative Criticism (Limitations & Pitfalls)

No financial model is perfect. While our pricing engine is highly optimized and numerically stable, a professional quant must criticize its assumptions before putting capital at risk:

### A. Assumption of Constant Volatility (The "Volatility Smile" Problem)
* **The Code**: The Black-Scholes-Merton model assumes that volatility ($\sigma$) is constant across all strike prices and maturities.
* **The Reality**: In real-world option markets, out-of-the-money Put options trade at significantly higher implied volatilities than at-the-money options. This is known as the **Volatility Smile** or **Volatility Surface** (reflecting market fears of stock market crashes).
* **The Critique**: If you price options using a single flat volatility, you will severely underprice out-of-the-money puts and overprice out-of-the-money calls.

### B. Continuous Dividend Yield Assumption
* **The Code**: Both the Black-Scholes analytical formulas and the binomial tree assume a continuous, continuously-compounded dividend yield ($q$).
* **The Reality**: Companies do not pay dividends continuously; they pay discrete cash dividends (e.g., $0.50 per share) on specific ex-dividend dates.
* **The Critique**: Approximating discrete cash payouts with a continuous yield causes systematic pricing errors for stocks, especially for options expiring near dividend dates. It can also lead to incorrect early-exercise decisions for American options.

### C. Flat, Constant Risk-Free Interest Rate
* **The Code**: The engine utilizes a single continuous interest rate ($r$).
* **The Reality**: The yield curve is not flat. Capital has different interest rates depending on the duration (e.g., 1-month vs. 10-year Treasury yields).
* **The Critique**: Options portfolio risk desks must discount future cash flows using the actual yield curve (e.g., LIBOR/SOFR swap curves interpolated to the option's exact expiration day) rather than a static rate.

### D. Pathwise Greek Limitations in Monte Carlo
* **The Code**: The Monte Carlo engine calculates Delta and Vega using simple Bump-and-Reprice finite difference.
* **The Reality**: For digital options or barrier options with sharp payoff discontinuities (e.g., barrier is knocked out if price reaches $115$), finite difference shifts can cause massive volatility and statistical noise in Greeks.
* **The Critique**: In highly discontinuous exotic contracts, standard finite-difference Greeks fail to converge. Advanced quants use **Pathwise Differentiation (Infinitesimal Perturbation Analysis)** or the **Likelihood Ratio Method** to get stable, non-stochastic Greeks.

---

## 3. How to Upgrade this Code to "Production-Grade"

If you were preparing this codebase for a live, institutional trading floor, here is the implementation roadmap you should follow:

### A. Implement a Volatility Surface Interpolator
* Replace the flat `sigma` parameter with a **Volatility Surface object**.
* Map current market option chain prices, extract their implied volatilities, and construct an interpolator (using **SVI (Stochastic Volatility Inspired)** or **SABR Stochastic Volatility Model**).
* For any queried option, look up its specific strike ($K$) and maturity ($T$) on the surface to fetch the exact smile-adjusted volatility.

### B. Add Discrete Dividend Support to the Binomial Tree
* Modify the Binomial Tree backward induction loops to account for discrete cash dividends:
  * On an ex-dividend date, shift all stock price tree nodes downward by the dividend cash amount: $S \to S - D$.
  * This is slightly complex because it makes the tree "non-recombining" (branches don't meet anymore, causing node count to grow exponentially). Solve this by tracking a "free dividend" tree or using a finite-difference grid solver.

### C. Integrate Yield Curve Bootstrapping
* Replace the flat risk-free rate `r` with an interest rate curve object.
* Bootstrap a continuous yield curve from market deposits, futures, and interest rate swaps.
* Discount cash flows from step $t_i$ to $t_j$ using the precise forward rates derived from the curve.

### D. Switch from Binomial Trees to Finite Difference PDE Solvers
* While Binomial Trees are easy to understand, **Finite Difference Methods (FDM)** (like Implicit or Crank-Nicolson schemes) are much more robust.
* PDE solvers solve the Black-Scholes partial differential equation on a structured grid. This allows you to easily handle complex boundary conditions, multiple discrete dividends, barrier conditions, and early-exercise style contracts in a unified framework.

### E. Implement Portfolio Delta-Hedging Simulations
* Build a simulation engine that tests the effectiveness of a delta-neutral hedge over time.
* Simulate a stock price path, update the option's delta, buy/sell the underlying shares daily to rebalance the hedge, and record transaction costs. This evaluates the real-world tracking error of your Greeks.
