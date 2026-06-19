import pytest
import numpy as np
from engine.black_scholes import BlackScholesEngine
from engine.binomial_tree import BinomialTreeEngine
from engine.implied_vol import ImpliedVolatilitySolver
from engine.monte_carlo import MonteCarloEngine

def test_black_scholes_correctness():
    """Verify Black-Scholes analytical price and Greeks against standard test cases."""
    S = 100.0
    K = 100.0
    T = 1.0
    r = 0.05
    sigma = 0.20
    q = 0.0
    
    # Check Call
    call_greeks = BlackScholesEngine.calculate_greeks(S, K, T, r, sigma, q, 'call')
    assert isinstance(call_greeks, dict)
    assert abs(call_greeks['price'] - 10.450585) < 1e-4
    assert abs(call_greeks['delta'] - 0.63683) < 1e-4
    assert abs(call_greeks['gamma'] - 0.01876) < 1e-4
    assert abs(call_greeks['vega'] - 37.524) < 1e-2
    assert abs(call_greeks['theta'] - (-6.414)) < 1e-2
    assert abs(call_greeks['rho'] - 53.232) < 1e-2
    
    # Check Put
    put_greeks = BlackScholesEngine.calculate_greeks(S, K, T, r, sigma, q, 'put')
    assert abs(put_greeks['price'] - 5.5735) < 1e-3
    assert abs(put_greeks['delta'] - (call_greeks['delta'] - 1.0)) < 1e-6
    assert abs(put_greeks['gamma'] - call_greeks['gamma']) < 1e-6
    assert abs(put_greeks['vega'] - call_greeks['vega']) < 1e-6

def test_binomial_tree_european_vs_bs():
    """Verify Binomial tree pricing converges to Black-Scholes for European options."""
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
    
    bs_call = BlackScholesEngine.calculate_greeks(S, K, T, r, sigma, option_type='call')
    tree_call = BinomialTreeEngine.pricing_and_greeks(S, K, T, r, sigma, N=200, option_type='call', exercise_style='european')
    
    # Price should be extremely close (usually within 0.01 for N=200)
    assert abs(tree_call['price'] - bs_call['price']) < 0.02
    # Delta and Gamma should also be extremely close
    assert abs(tree_call['delta'] - bs_call['delta']) < 0.01
    assert abs(tree_call['gamma'] - bs_call['gamma']) < 0.005

def test_binomial_tree_american_premium():
    """Verify American Put option is priced higher or equal to European Put due to early exercise."""
    S, K, T, r, sigma = 90.0, 100.0, 0.5, 0.05, 0.30
    
    euro_put = BinomialTreeEngine.pricing_and_greeks(S, K, T, r, sigma, N=150, option_type='put', exercise_style='european')
    amer_put = BinomialTreeEngine.pricing_and_greeks(S, K, T, r, sigma, N=150, option_type='put', exercise_style='american')
    
    # American put must be worth more than European put when deep in-the-money
    assert amer_put['price'] > euro_put['price']
    # Delta should be negative
    assert amer_put['delta'] < 0.0

def test_implied_volatility_solver():
    """Verify that the implied volatility solver recovers the correct volatility."""
    S, K, T, r, q = 100.0, 95.0, 0.5, 0.04, 0.01
    true_vol = 0.25
    
    # Calculate BS price
    greeks = BlackScholesEngine.calculate_greeks(S, K, T, r, true_vol, q, 'call')
    mkt_price = greeks['price']
    
    # Solve for IV
    solved_vol = ImpliedVolatilitySolver.solve_iv(mkt_price, S, K, T, r, q, 'call')
    assert abs(solved_vol - true_vol) < 1e-5

def test_monte_carlo_vs_bs():
    """Verify Monte Carlo prices align with Black-Scholes for European options within standard error."""
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
    
    bs_call = BlackScholesEngine.calculate_greeks(S, K, T, r, sigma, option_type='call')
    mc_call = MonteCarloEngine.pricing_and_greeks(S, K, T, r, sigma, option_style='european', num_paths=15000, num_steps=50, seed=123)
    
    # Monte Carlo price must be within 3 standard errors of the Black-Scholes price
    assert abs(mc_call['price'] - bs_call['price']) < 3.0 * mc_call['std_error']
    # Delta and Vega should be reasonably close
    assert abs(mc_call['delta'] - bs_call['delta']) < 0.05
    assert abs(mc_call['vega'] - bs_call['vega']) < 5.0
