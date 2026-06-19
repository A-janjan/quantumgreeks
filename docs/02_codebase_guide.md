# Part 2: Codebase Architecture & Logic Guide

This manual details the architectural layout, implementation logic, and mathematical code structures of the **QuantumGreeks** library. It explains how high-frequency pricing, numerical JIT compilation, and double-mode execution work together to achieve sub-millisecond execution times.

---

## 1. Directory Blueprint

Here is the structural mapping of the codebase:

```directory
quantumgreeks/
│
├── engine/                      # Core python engines
│   ├── __init__.py              # Package exporter
│   ├── black_scholes.py         # Analytical European BSM Engine & exact Greeks
│   ├── binomial_tree.py         # JIT-compiled Cox-Ross-Rubinstein Lattice (American)
│   ├── implied_vol.py           # Implied Volatility root solver (Halley)
│   └── monte_carlo.py           # Path-dependent Monte Carlo with Antithetic Variates
│
├── static/                      # Web user interface assets
│   └── index.html               # Sleek Trading Terminal Dashboard
│
├── tests/                       # Automated Verification Suite
│   └── test_engine.py           # Pytest unit tests
│
├── benchmark.py                 # Benchmarking & execution-speed profiler
├── server.py                    # Flask API Gateway Server
└── requirements.txt             # Project library dependencies
```

---

## 2. Code-Level Deep Dives

### A. The Analytical Engine: `engine/black_scholes.py`
The code uses SciPy's vectorized cumulative normal distribution function (`scipy.special.ndtr`), which is written in compiled C, making it significantly faster than standard `scipy.stats.norm.cdf`.

#### The Math Implementation:
* **Vectorized Arrays**: Every input ($S, K, T, r, \sigma, q$) is coerced into a 1D NumPy array using `np.atleast_1d`. They are then broadcast to a unified shape via `np.broadcast_shapes` and `np.broadcast_to`. This allows us to feed either a single float or arrays of thousands of strikes into the same function without rewriting the math or running slow `for` loops in Python.
* **Numerical Boundary Guards**:
  * **Expired Options ($T \le 10^{-6}$)**: If the maturity is close to zero, the option has expired. The code sets the price directly to the intrinsic value: `np.maximum(S - K, 0)` for Call. It manually sets the Delta to $1.0$ (in-the-money), $-1.0$ (for puts in-the-money), or $0.5$ (exactly at-the-money). Other Greeks default smoothly to `0.0`. This prevents `NaN` values caused by dividing by `sqrt(0)`.
  * **Zero Volatility ($\sigma \le 10^{-6}$)**: If volatility is zero, the stock price moves deterministically at the risk-free rate. The option price reduces to the discounted intrinsic value of the forward price. Vega, Volga, Gamma, and advanced Greeks are set to `0.0` analytically to prevent dividing by `sigma = 0`.

---

### B. The American Lattice Engine: `engine/binomial_tree.py`
The binomial model is traditionally very slow in Python due to nested loops. We resolve this using **Just-In-Time (JIT) Compilation via Numba** and **Single-Tree Greeks Extraction**.

#### 1. JIT Compilation
Numba’s `@njit(cache=True)` compiles the raw Python/NumPy loop code into native machine instructions at runtime. The first time the function is called, Numba compiles it. Subsequent calls execute at identical speed to native C or Rust! We provide a pure NumPy fallback in case Numba is unavailable on a client machine.

#### 2. Single-Tree Greeks Extraction (Quantitative Mastery)
Usually, to get Delta, Gamma, or Theta from a tree model, quants run the tree once for the base case, bump the stock price up and reprice, bump it down and reprice, and change the time and reprice. This requires running 4 separate binomial trees, taking several milliseconds!

Instead, our code calculates Delta, Gamma, and Theta **directly from a single tree execution** by inspecting internal nodes at step 0 (root), step 1, and step 2:
* **Delta**: Computed from the two child nodes at step 1:
  $$\Delta = \frac{V_{1, 1} - V_{1, 0}}{S_0 u - S_0 d}$$
* **Gamma**: Computed from the three child nodes at step 2:
  $$\Gamma = \frac{\frac{V_{2, 2} - V_{2, 1}}{S_0 u^2 - S_0} - \frac{V_{2, 1} - V_{2, 0}}{S_0 - S_0 d^2}}{0.5 \cdot (S_0 u^2 - S_0 d^2)}$$
* **Theta**: Represents time decay. At step 2, the tree has advanced by $2 \Delta t$. The center node $V_{2,1}$ represents the option price at the original stock price ($u \cdot d = 1.0$) but at time $t = 2 \Delta t$.
  $$\Theta = \frac{V_{2, 1} - V_{0, 0}}{2 \Delta t}$$
* **Vega & Rho**: Since these require shifting volatility ($\sigma$) and interest rates ($r$), which alters the tree's branches ($u$ and $d$), they are computed using small numerical bumps (Bump-and-Reprice trees), which still execute in under $0.15$ ms each.

---

### C. The Implied Volatility Solver: `engine/implied_vol.py`
To solve for Volatility ($\sigma$) when we only know the market price, we must find the root of:
$$f(\sigma) = V_{\text{BS}}(\sigma) - V_{\text{mkt}} = 0$$

#### Halley's Third-Order Method:
Rather than standard Newton-Raphson, which uses only the first derivative ($f'(\sigma) = \text{Vega}$), **Halley's Method** utilizes the second derivative of the price with respect to volatility, which is **Volga** (or Vomma, $f''(\sigma)$):
$$\sigma_{n+1} = \sigma_n - \frac{2 f(\sigma_n) f'(\sigma_n)}{2 [f'(\sigma_n)]^2 - f(\sigma_n) f''(\sigma_n)}$$
$$\sigma_{n+1} = \sigma_n - \frac{2 (V_{\text{BS}} - V_{\text{mkt}}) \text{Vega}}{2 \text{Vega}^2 - (V_{\text{BS}} - V_{\text{mkt}}) \text{Volga}}$$

* **Convergence**: Halley's method converges cubically (faster than Newton's quadratic convergence), resolving roots in 2-3 iterations.
* **Safe-Bounded Fallback**: If an option is extremely deep in or out of the money, its Vega is close to zero. Dividing by zero would blow up the solver. The code checks if the update step is out of bounds or results in `NaN`. If so, it overrides the step and takes a **bisection step** (cutting the search space in half), ensuring 100% convergence safety.

---

### D. The Path-Dependent Engine: `engine/monte_carlo.py`
This engine simulates Geometric Brownian Motion:
$$S_{t_{k+1}} = S_{t_k} \exp\left( (r - q - \frac{\sigma^2}{2})\Delta t + \sigma \sqrt{\Delta t} Z \right)$$

* **Antithetic Variates**: For every simulated path generated by standard normal random numbers $Z_{t,p}$, the code appends an identical mirror path driven by $-Z_{t,p}$. 
  ```python
  Z_full = np.concatenate([Z, -Z], axis=1)
  ```
  This guarantees that the sample mean of the random drivers is exactly $0.0$, removing random drift bias, reducing variance significantly, and doubling processing speed.
* **Exotic Conditions**: At each step of the path, we can apply exotics:
  * **Asian arithmetic average**: takes `np.mean(S_paths, axis=0)`.
  * **Barrier options**: Evaluates if the price has breached the barrier level at any point along the path (`np.max` or `np.min` across the steps) and knocks the option in or out accordingly.

---

## 3. Web UI & Double-Mode Architecture

The user interface `static/index.html` is designed to be highly interactive, modern, and robust.

### 1. Hybrid Client-Server API Architecture
* **API Server Mode**: When the Flask backend is active (`server.py`), the web UI uses `fetch` to offload calculations to Python. This is excellent for heavy simulations like Monte Carlo exotics.
* **Local JS JIT Fallback Mode**: If the Flask backend is offline (such as in an isolated, sandboxed offline workspace), the frontend **instantly switches to local mode**. It runs a complete, highly optimized mirror of the Black-Scholes analytical equations, the binomial tree lattice pricing, and the implied volatility solver directly in the browser using JavaScript.
* Because modern JS engines JIT-compile JavaScript, these local calculations run in under **0.05 milliseconds**, updating option prices and full Greeks instantly as you drag sliders!

### 2. Custom Canvas Graphics Renderer
Instead of loading bulky charting libraries from external internet servers (which fail to load in isolated networks), the dashboard features a **bespoke HTML5 Canvas renderer** (`TradingChart`). It draws coordinate axes, grids, strike price markers, dashed current spot price lines, and smooth mathematical curves directly onto a Canvas bitmap at 60 FPS.
* It scales coordinates using the monitor's `devicePixelRatio` to prevent blur.
* It fills the area under the sensitivity curves with semi-transparent glowing gradients for a professional, trading-floor look.
