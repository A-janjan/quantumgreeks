# Part 1: Options Theory & Greeks Core Concepts

Welcome to the world of Quantitative Finance! If you are a beginner, this guide is designed to take you from a basic understanding of what a financial derivative is, up to the complex mathematical risk sensitivities known as "The Greeks".

---

## 1. What is an Option?
An **option** is a financial contract that gives the buyer the **right** (but not the obligation) to buy or sell an underlying asset (such as a stock, index, or commodity) at a pre-determined price, on or before a specified date.

There are two primary types of options:
1. **Call Option**: The right to **buy** the underlying stock at the strike price ($K$). You buy a Call if you expect the stock price ($S$) to rise.
2. **Put Option**: The right to **sell** the underlying stock at the strike price ($K$). You buy a Put if you expect the stock price ($S$) to fall.

### Key Terminology:
* **Spot Price ($S$)**: The current market price of the underlying stock.
* **Strike Price ($K$)**: The locked-in price at which the option holder can buy or sell the stock.
* **Time to Maturity ($T$)**: The remaining lifespan of the option contract (expressed in years).
* **Volatility ($\sigma$)**: A measure of how much the stock price fluctuates. Higher volatility means larger price swings, which makes options more valuable (as there is a higher probability of expiring deep in-the-money).
* **Risk-free Interest Rate ($r$)**: The annualized rate of return on a riskless investment (e.g., government bonds).
* **Dividend Yield ($q$)**: The annualized rate of dividends paid out by the underlying stock (paid continuously in the Black-Scholes model).

---

## 2. Option Exercise Styles
* **European Options**: Can only be exercised on the exact day of expiration ($T$).
* **American Options**: Can be exercised at **any time** on or before expiration ($T$). This early-exercise feature makes American options more complex to price, and generally more valuable than European options (especially for Put options, where immediate exercise gives you cash which can earn interest).

---

## 3. Mathematical Foundations: The Black-Scholes-Merton Model
In 1973, Fischer Black, Myron Scholes, and Robert Merton derived a partial differential equation (PDE) that solved the fair price of a European option. Under the assumptions of a continuous-time random walk (Geometric Brownian Motion) and a frictionless, arbitrage-free market, they arrived at the closed-form solutions:

### Call Price ($C$):
$$C = S e^{-q T} N(d_1) - K e^{-r T} N(d_2)$$

### Put Price ($P$):
$$P = K e^{-r T} N(-d_2) - S e^{-q T} N(-d_1)$$

Where:
$$d_1 = \frac{\ln(S/K) + (r - q + \frac{\sigma^2}{2})T}{\sigma\sqrt{T}}$$
$$d_2 = d_1 - \sigma\sqrt{T}$$

* $N(x)$ is the cumulative standard normal distribution function (probability that a standard normal variable is less than $x$).
* $e^{-rT}$ and $e^{-qT}$ are continuous discounting factors for cash and dividend stock payouts, respectively.

---

## 4. The Option Greeks: Risk Sensitivities
The "Greeks" are the partial derivatives of the option price with respect to the input parameters. They quantify how your option value will change as the market moves, and are the core tools for portfolio hedging and risk management on Wall Street.

### A. First-Order Greeks (Direct Sensitivities)

#### 1. Delta ($\Delta$)
* **Definition**: $\Delta = \frac{\partial V}{\partial S}$ (First derivative of price with respect to stock price).
* **What it tells you**: If the stock price increases by $1.00, your option price will change by approximately $\Delta$.
* **Interpretation**: Call Delta ranges from $0.0$ to $1.0$. Put Delta ranges from $-1.0$ to $0.0$. It represents the **hedge ratio** (how many shares of stock you must buy/sell to offset option risk) and is often used as a rough proxy for the probability of expiring in-the-money.

#### 2. Gamma ($\Gamma$)
* **Definition**: $\Gamma = \frac{\partial^2 V}{\partial S^2} = \frac{\partial \Delta}{\partial S}$ (Second derivative of price, or first derivative of Delta, with respect to stock price).
* **What it tells you**: If the stock price increases by $1.00, how much will your Delta change?
* **Interpretation**: Gamma represents **convexity**. High Gamma means Delta is highly unstable (sensitive to stock moves), which is typical for near-the-money options close to expiration. Both Call and Put options always have positive Gamma.

#### 3. Vega ($\nu$)
* **Definition**: $\nu = \frac{\partial V}{\partial \sigma}$ (First derivative of price with respect to Volatility).
* **What it tells you**: If volatility increases by $1\%$ absolute (e.g., $20\%$ to $21\%$), how much will the option price change?
* **Interpretation**: Both Calls and Puts have positive Vega. Long-dated options have much higher Vega than short-dated ones, since there is more time for volatility to impact the final stock distribution.

#### 4. Theta ($\Theta$)
* **Definition**: $\Theta = \frac{\partial V}{\partial T}$ (First derivative of price with respect to Time decay).
* **What it tells you**: How much value does the option lose every day just by sitting still, assuming no other parameters move?
* **Interpretation**: Since options expire, they are "wasting assets". Theta is almost always negative for option buyers. Time decay accelerates dramatically as the option gets closer to expiration.

#### 5. Rho ($\rho$)
* **Definition**: $\rho = \frac{\partial V}{\partial r}$ (First derivative of price with respect to Interest Rate).
* **What it tells you**: If the risk-free interest rate rises by $1\%$ absolute, how much will the option price change?
* **Interpretation**: Calls have positive Rho (higher rates make buying the stock later more attractive), while Puts have negative Rho.

---

### B. Second and Third-Order Greeks (Cross & Higher Sensitivities)

When trading large, leveraged institutional portfolios, first-order Greeks are not enough. High-frequency option desks track advanced Greeks:

#### 1. Vanna ($\frac{\partial^2 V}{\partial S \partial \sigma}$)
* Measures how **Delta** changes as **Volatility** shifts. It is highly important for maintaining a delta-hedged position as market panic (volatility) spikes.

#### 2. Volga / Vomma ($\frac{\partial^2 V}{\partial \sigma^2}$)
* Measures how **Vega** changes as **Volatility** shifts (volatility-of-volatility sensitivity). It indicates the acceleration of your volatility exposure.

#### 3. Charm ($\frac{\partial^2 V}{\partial S \partial T}$)
* Also known as **Delta Decay**. It measures how **Delta** decays over time. Essential for managing overnight or over-the-weekend directional risk.

#### 4. Speed ($\frac{\partial^3 V}{\partial S^3}$)
* Measures how **Gamma** changes as the stock price moves (third derivative with respect to Spot). Describes the stability of your Gamma hedge.

#### 5. Color ($\frac{\partial^3 V}{\partial S^2 \partial T}$)
* Also known as **Gamma Decay**. It measures how **Gamma** decays over the passage of time. Highly critical for managing structural risk in gamma-hedged market-maker books.

---

## 5. Numerical Models for American & Exotic Options

The analytical Black-Scholes formula is restricted to European options. For more complex instruments, we use numerical methods:

### A. Binomial Option Pricing Model (Cox-Ross-Rubinstein Lattice)
Instead of continuous mathematics, we build a discrete, tree-like structure representing possible future paths of the stock price. 
1. Starting at spot $S_0$, the stock can either move up to $S_0 u$ or down to $S_0 d$ at each step.
2. We construct the tree forward to expiration $T$.
3. We calculate the option's payout at maturity.
4. We work backward in time, discounting expected future values at each node.
5. **American Feature**: At every single node, we compare the discounted expected value from holding the option against the immediate cash payout from exercising early. We take the maximum of the two. This makes lattice methods ideal for pricing American options.

### B. Monte Carlo Simulation
For path-dependent options (such as Asian options where the payout depends on the average stock price over the entire lifespan), we cannot easily use analytical formulas or trees. 
1. We simulate thousands of random, realistic stock price paths using **Geometric Brownian Motion**.
2. We evaluate the payoff of the option on each individual path.
3. We take the average payoff across all simulated paths and discount it back to the present day.
4. **Antithetic Variates**: A technique to reduce simulation variance. For every simulated stock price path driven by random standard normals $+Z$, we simultaneously simulate its exact mirror path driven by $-Z$. This guarantees symmetry and significantly reduces statistical noise (standard error), making the model much more stable.
