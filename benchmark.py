import time
import numpy as np
from engine.black_scholes import BlackScholesEngine
from engine.binomial_tree import BinomialTreeEngine
from engine.implied_vol import ImpliedVolatilitySolver
from engine.monte_carlo import MonteCarloEngine

def run_benchmarks():
    print("=" * 60)
    print("           OPTIONS PRICING ENGINE BENCHMARKS            ")
    print("=" * 60)
    
    # --- Benchmark 1: Black-Scholes Analytical Greeks for a Single Option ---
    start = time.perf_counter()
    greeks_single = BlackScholesEngine.calculate_greeks(
        S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.20, q=0.02, option_type='call'
    )
    duration_single_ms = (time.perf_counter() - start) * 1000.0
    print(f"1. Single Option Analytical Greeks (Black-Scholes):")
    print(f"   - Price: {greeks_single['price']:.6f}")
    print(f"   - Delta: {greeks_single['delta']:.6f}")
    print(f"   - Gamma: {greeks_single['gamma']:.6f}")
    print(f"   - Vega:  {greeks_single['vega']:.6f}")
    print(f"   - Theta: {greeks_single['theta']:.6f}")
    print(f"   - Rho:   {greeks_single['rho']:.6f}")
    print(f"   - Advanced Greeks (Vanna/Volga/Charm/Speed/Color): Calculated!")
    print(f"   - Execution Time: {duration_single_ms:.4f} ms  (Target: < 5 ms) - {'PASSED' if duration_single_ms < 5 else 'FAILED'}")
    print("-" * 60)

    # --- Benchmark 2: Black-Scholes Vectorized Portfolio (10,000 contracts) ---
    N_contracts = 10000
    S_arr = np.random.uniform(80.0, 120.0, N_contracts)
    K_arr = np.random.uniform(80.0, 120.0, N_contracts)
    T_arr = np.random.uniform(0.1, 2.0, N_contracts)
    r_arr = np.random.uniform(0.01, 0.08, N_contracts)
    sigma_arr = np.random.uniform(0.10, 0.50, N_contracts)
    q_arr = np.random.uniform(0.0, 0.05, N_contracts)
    
    start = time.perf_counter()
    greeks_portfolio = BlackScholesEngine.calculate_greeks(
        S=S_arr, K=K_arr, T=T_arr, r=r_arr, sigma=sigma_arr, q=q_arr, option_type='call'
    )
    duration_portfolio_ms = (time.perf_counter() - start) * 1000.0
    print(f"2. Portfolio Greeks (Black-Scholes, N={N_contracts:,} contracts):")
    print(f"   - Calculated Delta, Gamma, Vega, Theta, Rho, Vanna, Volga, Charm, Speed, and Color")
    print(f"   - Total Execution Time: {duration_portfolio_ms:.4f} ms")
    print(f"   - Avg Time per Contract: {duration_portfolio_ms / N_contracts * 1000.0:.4f} microseconds")
    print(f"   - Execution Time: {duration_portfolio_ms:.4f} ms  (Target: < 5 ms) - {'PASSED' if duration_portfolio_ms < 5 else 'FAILED'}")
    print("-" * 60)

    # --- Benchmark 3: American Binomial Option Pricing & Greeks (N=150 steps) ---
    # We run it once to warm up the JIT compiler if Numba is active
    _ = BinomialTreeEngine.pricing_and_greeks(
        S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.20, q=0.02, N=150, option_type='call', exercise_style='american'
    )
    
    # Actual timed run
    start = time.perf_counter()
    greeks_tree = BinomialTreeEngine.pricing_and_greeks(
        S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.20, q=0.02, N=150, option_type='call', exercise_style='american'
    )
    duration_tree_ms = (time.perf_counter() - start) * 1000.0
    print(f"3. American Option (CRR Binomial Tree, N=150 steps):")
    print(f"   - Price: {greeks_tree['price']:.6f}")
    print(f"   - Delta: {greeks_tree['delta']:.6f}")
    print(f"   - Gamma: {greeks_tree['gamma']:.6f}")
    print(f"   - Vega:  {greeks_tree['vega']:.6f}")
    print(f"   - Theta: {greeks_tree['theta']:.6f}")
    print(f"   - Rho:   {greeks_tree['rho']:.6f}")
    print(f"   - Execution Time: {duration_tree_ms:.4f} ms  (Target: < 5 ms) - {'PASSED' if duration_tree_ms < 5 else 'FAILED'}")
    print("-" * 60)

    # --- Benchmark 4: Vectorized Implied Volatility Solver (1,000 contracts) ---
    N_iv = 1000
    S_iv = np.full(N_iv, 100.0)
    K_iv = np.random.uniform(90.0, 110.0, N_iv)
    T_iv = np.full(N_iv, 0.5)
    r_iv = np.full(N_iv, 0.05)
    q_iv = np.full(N_iv, 0.0)
    true_sigma = np.random.uniform(0.15, 0.45, N_iv)
    
    # Generate prices to solve
    prices_to_solve = BlackScholesEngine.calculate_greeks(
        S=S_iv, K=K_iv, T=T_iv, r=r_iv, sigma=true_sigma, q=q_iv, option_type='call'
    )['price']
    
    start = time.perf_counter()
    solved_ivs = ImpliedVolatilitySolver.solve_iv(
        mkt_price=prices_to_solve, S=S_iv, K=K_iv, T=T_iv, r=r_iv, q=q_iv, option_type='call'
    )
    duration_iv_ms = (time.perf_counter() - start) * 1000.0
    
    # Measure error
    valid_mask = ~np.isnan(solved_ivs)
    max_error = np.max(np.abs(solved_ivs[valid_mask] - true_sigma[valid_mask])) if np.any(valid_mask) else 0.0
    
    print(f"4. Vectorized Implied Volatility Solver (N={N_iv:,} contracts):")
    print(f"   - Total Solved: {np.sum(valid_mask)} / {N_iv}")
    print(f"   - Max Solved Error: {max_error:.2e}")
    print(f"   - Execution Time: {duration_iv_ms:.4f} ms  (Target: < 5 ms) - {'PASSED' if duration_iv_ms < 5 else 'FAILED'}")
    print("=" * 60)

if __name__ == "__main__":
    run_benchmarks()
