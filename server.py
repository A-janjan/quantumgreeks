import os
import time
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from engine.black_scholes import BlackScholesEngine
from engine.binomial_tree import BinomialTreeEngine
from engine.implied_vol import ImpliedVolatilitySolver
from engine.monte_carlo import MonteCarloEngine

app = Flask(__name__, static_folder='static', static_url_path='/static')

# Create static folder if it doesn't exist
os.makedirs('static', exist_ok=True)

@app.route('/')
def index():
    """Serve the web dashboard."""
    return send_from_directory('static', 'index.html')

@app.route('/api/price', methods=['POST'])
def api_price():
    """
    Computes option price and Greeks for the given parameters.
    """
    data = request.json or {}
    try:
        S = float(data.get('S', 100.0))
        K = float(data.get('K', 100.0))
        T = float(data.get('T', 1.0))
        r = float(data.get('r', 0.05))
        sigma = float(data.get('sigma', 0.20))
        q = float(data.get('q', 0.0))
        option_type = data.get('option_type', 'call').lower()
        model = data.get('model', 'black_scholes').lower()
        N = int(data.get('N', 150))
        exercise_style = data.get('exercise_style', 'american').lower()
        
        # Validation
        if S <= 0 or K <= 0 or T < 0 or sigma < 0:
            return jsonify({'error': 'Invalid parameters. S, K must be > 0. T, sigma must be >= 0.'}), 400
            
        start_time = time.perf_counter()
        
        if model == 'black_scholes':
            greeks = BlackScholesEngine.calculate_greeks(S, K, T, r, sigma, q, option_type)
        elif model == 'binomial':
            greeks = BinomialTreeEngine.pricing_and_greeks(S, K, T, r, sigma, q, N, option_type, exercise_style)
        else:
            return jsonify({'error': f'Unknown pricing model: {model}'}), 400
            
        calc_time_ms = (time.perf_counter() - start_time) * 1000.0
        
        # Package and return results
        greeks['calc_time_ms'] = calc_time_ms
        return jsonify(greeks)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/chain', methods=['POST'])
def api_chain():
    """
    Generates an option chain of prices and Greeks centered around a spot price.
    """
    data = request.json or {}
    try:
        S = float(data.get('S', 100.0))
        T = float(data.get('T', 1.0))
        r = float(data.get('r', 0.05))
        sigma = float(data.get('sigma', 0.20))
        q = float(data.get('q', 0.0))
        
        # We generate strikes: Spot * [0.8, 1.2] in steps of 2.5%
        strikes = np.linspace(0.8 * S, 1.2 * S, 17)
        strikes = np.round(strikes, 1)
        
        start_time = time.perf_counter()
        
        # Vectorized calculation for calls and puts
        calls = BlackScholesEngine.calculate_greeks(S, strikes, T, r, sigma, q, 'call')
        puts = BlackScholesEngine.calculate_greeks(S, strikes, T, r, sigma, q, 'put')
        
        calc_time_ms = (time.perf_counter() - start_time) * 1000.0
        
        chain = []
        for i, K in enumerate(strikes):
            chain.append({
                'strike': float(K),
                'call': {
                    'price': float(calls['price'][i]),
                    'delta': float(calls['delta'][i]),
                    'gamma': float(calls['gamma'][i]),
                    'vega': float(calls['vega'][i]),
                    'theta': float(calls['theta'][i]),
                },
                'put': {
                    'price': float(puts['price'][i]),
                    'delta': float(puts['delta'][i]),
                    'gamma': float(puts['gamma'][i]),
                    'vega': float(puts['vega'][i]),
                    'theta': float(puts['theta'][i]),
                }
            })
            
        return jsonify({
            'chain': chain,
            'calc_time_ms': calc_time_ms
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/portfolio', methods=['POST'])
def api_portfolio():
    """
    Simulates a portfolio of options across a grid of spot prices,
    calculating aggregate risk (Value, Delta, Gamma, Vega, Theta, P&L profile).
    """
    data = request.json or {}
    try:
        positions = data.get('positions', [])
        r = float(data.get('r', 0.05))
        sigma = float(data.get('sigma', 0.20))
        q = float(data.get('q', 0.0))
        base_S = float(data.get('S', 100.0))
        
        if not positions:
            return jsonify({'portfolio_value': 0.0, 'delta': 0.0, 'gamma': 0.0, 'vega': 0.0, 'theta': 0.0, 'sim_grid': []})
            
        # Define spot simulation grid: base_S * [0.7, 1.3]
        spot_grid = np.linspace(0.7 * base_S, 1.3 * base_S, 50)
        
        start_time = time.perf_counter()
        
        # Aggregate Greeks at base_S
        base_portfolio_value = 0.0
        base_delta = 0.0
        base_gamma = 0.0
        base_vega = 0.0
        base_theta = 0.0
        
        # Grid metrics
        grid_pnl = np.zeros_like(spot_grid)
        grid_delta = np.zeros_like(spot_grid)
        grid_gamma = np.zeros_like(spot_grid)
        grid_vega = np.zeros_like(spot_grid)
        
        for pos in positions:
            qty = float(pos.get('qty', 1.0))
            K = float(pos.get('K', 100.0))
            T = float(pos.get('T', 1.0))
            option_type = pos.get('option_type', 'call').lower()
            
            # Base spot price Greeks
            g_base = BlackScholesEngine.calculate_greeks(base_S, K, T, r, sigma, q, option_type)
            base_portfolio_value += qty * g_base['price']
            base_delta += qty * g_base['delta']
            base_gamma += qty * g_base['gamma']
            base_vega += qty * g_base['vega']
            base_theta += qty * g_base['theta']
            
            # Grid simulation
            g_grid = BlackScholesEngine.calculate_greeks(spot_grid, K, T, r, sigma, q, option_type)
            grid_pnl += qty * (g_grid['price'] - g_base['price'])
            grid_delta += qty * g_grid['delta']
            grid_gamma += qty * g_grid['gamma']
            grid_vega += qty * g_grid['vega']
            
        calc_time_ms = (time.perf_counter() - start_time) * 1000.0
        
        sim_grid = []
        for i, S in enumerate(spot_grid):
            sim_grid.append({
                'spot': float(S),
                'pnl': float(grid_pnl[i]),
                'delta': float(grid_delta[i]),
                'gamma': float(grid_gamma[i]),
                'vega': float(grid_vega[i])
            })
            
        return jsonify({
            'portfolio_value': base_portfolio_value,
            'delta': base_delta,
            'gamma': base_gamma,
            'vega': base_vega,
            'theta': base_theta,
            'sim_grid': sim_grid,
            'calc_time_ms': calc_time_ms
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/exotic', methods=['POST'])
def api_exotic():
    """
    Prices exotic/custom options using Monte Carlo simulation.
    """
    data = request.json or {}
    try:
        S = float(data.get('S', 100.0))
        K = float(data.get('K', 100.0))
        T = float(data.get('T', 1.0))
        r = float(data.get('r', 0.05))
        sigma = float(data.get('sigma', 0.20))
        q = float(data.get('q', 0.0))
        option_type = data.get('option_type', 'call').lower()
        option_style = data.get('option_style', 'asian_arithmetic').lower()
        barrier_level = data.get('barrier_level')
        if barrier_level is not None:
            barrier_level = float(barrier_level)
        barrier_type = data.get('barrier_type')
        num_paths = int(data.get('num_paths', 20000))
        num_steps = int(data.get('num_steps', 100))
        
        start_time = time.perf_counter()
        
        mc_results = MonteCarloEngine.pricing_and_greeks(
            S=S, K=K, T=T, r=r, sigma=sigma, q=q,
            option_type=option_type, option_style=option_style,
            barrier_level=barrier_level, barrier_type=barrier_type,
            num_paths=num_paths, num_steps=num_steps
        )
        
        calc_time_ms = (time.perf_counter() - start_time) * 1000.0
        mc_results['calc_time_ms'] = calc_time_ms
        
        return jsonify(mc_results)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/benchmark', methods=['GET'])
def api_benchmark():
    """
    Runs core engine benchmarks and returns performance metrics.
    """
    try:
        # Measure Black-Scholes single
        t0 = time.perf_counter()
        _ = BlackScholesEngine.calculate_greeks(100.0, 100.0, 1.0, 0.05, 0.20, 0.0, 'call')
        bs_single_ms = (time.perf_counter() - t0) * 1000.0
        
        # Measure Black-Scholes portfolio (10,000 contracts)
        N_port = 10000
        S_arr = np.random.uniform(90.0, 110.0, N_port)
        K_arr = np.random.uniform(90.0, 110.0, N_port)
        T_arr = np.random.uniform(0.1, 1.5, N_port)
        r_arr = np.full(N_port, 0.05)
        sigma_arr = np.full(N_port, 0.25)
        
        t0 = time.perf_counter()
        _ = BlackScholesEngine.calculate_greeks(S_arr, K_arr, T_arr, r_arr, sigma_arr, 0.0, 'call')
        bs_portfolio_ms = (time.perf_counter() - t0) * 1000.0
        
        # Measure Binomial Tree American (150 steps)
        t0 = time.perf_counter()
        _ = BinomialTreeEngine.pricing_and_greeks(100.0, 100.0, 1.0, 0.05, 0.20, 0.0, 150, 'call', 'american')
        binomial_ms = (time.perf_counter() - t0) * 1000.0
        
        # Measure Implied Vol solver (1,000 contracts)
        N_iv = 1000
        S_iv = np.full(N_iv, 100.0)
        K_iv = np.random.uniform(90.0, 110.0, N_iv)
        prices = np.random.uniform(5.0, 15.0, N_iv)
        
        t0 = time.perf_counter()
        _ = ImpliedVolatilitySolver.solve_iv(prices, S_iv, K_iv, 0.5, 0.05, 0.0, 'call')
        iv_ms = (time.perf_counter() - t0) * 1000.0
        
        return jsonify({
            'bs_single_ms': bs_single_ms,
            'bs_portfolio_ms': bs_portfolio_ms,
            'binomial_ms': binomial_ms,
            'iv_ms': iv_ms,
            'has_numba': HAS_NUMBA
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Serve Flask app on port 8080 (or any available port)
    app.run(host='0.0.0.0', port=5000, debug=True)
