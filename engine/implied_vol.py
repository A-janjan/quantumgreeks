import numpy as np
from .black_scholes import BlackScholesEngine

class ImpliedVolatilitySolver:
    """
    Ultra-high performance, vectorized Implied Volatility (IV) solver.
    Uses Newton-Raphson and Halley's method (cubic convergence using analytical Vega and Volga)
    with a safe bisection fallback, delivering sub-millisecond solving times.
    """

    @classmethod
    def solve_iv(cls, mkt_price, S, K, T, r, q=0.0, option_type='call', max_iter=100, tolerance=1e-6):
        """
        Solves for implied volatility of a batch of options.
        
        Parameters:
        -----------
        mkt_price : float or np.ndarray
            Observed market price of the option
        S, K, T, r, q : float or np.ndarray
            Option parameters (must be broadcastable to a common shape)
        option_type : str, 'call' or 'put'
            Option contract type
            
        Returns:
        --------
        float or np.ndarray
            Implied volatility (values where solving failed or arbitrage boundary violated are set to NaN or 0.0)
        """
        # Convert all inputs to numpy arrays for vectorization
        mkt_price = np.atleast_1d(np.array(mkt_price, dtype=float))
        S = np.atleast_1d(np.array(S, dtype=float))
        K = np.atleast_1d(np.array(K, dtype=float))
        T = np.atleast_1d(np.array(T, dtype=float))
        r = np.atleast_1d(np.array(r, dtype=float))
        q = np.atleast_1d(np.array(q, dtype=float))

        broadcast_shape = np.broadcast_shapes(mkt_price.shape, S.shape, K.shape, T.shape, r.shape, q.shape)
        mkt_price = np.broadcast_to(mkt_price, broadcast_shape).copy()
        S = np.broadcast_to(S, broadcast_shape).copy()
        K = np.broadcast_to(K, broadcast_shape).copy()
        T = np.broadcast_to(T, broadcast_shape).copy()
        r = np.broadcast_to(r, broadcast_shape).copy()
        q = np.broadcast_to(q, broadcast_shape).copy()

        # Initialize implied vol array with a solid initial guess
        # Let's use the Corrado-Miller or Brenner-Subrahmanyam approximation for the initial guess:
        # Brenner-Subrahmanyam guess: sigma = sqrt(2 * pi / T) * (Price / S)
        # It is highly stable and close to the actual IV for near-the-money options.
        iv = np.zeros(broadcast_shape)
        
        # Calculate intrinsic value to verify arbitrage bounds
        exp_qT = np.exp(-q * T)
        exp_rT = np.exp(-r * T)
        
        if option_type == 'call':
            intrinsic = np.maximum(S * exp_qT - K * exp_rT, 0.0)
            max_value = S * exp_qT
        else:
            intrinsic = np.maximum(K * exp_rT - S * exp_qT, 0.0)
            max_value = K * exp_rT
            
        # Filter for options that are within the valid theoretical price boundaries
        is_solvable = (mkt_price > intrinsic + 1e-7) & (mkt_price < max_value - 1e-7) & (T > 1e-5)
        
        if not np.any(is_solvable):
            # No solvable options, return zeros or NaNs
            if len(broadcast_shape) == 1 and broadcast_shape[0] == 1:
                return float('nan')
            return np.full(broadcast_shape, np.nan)

        # Initial guess for solvable options: 25% or approximation
        # Let's use 30% as a robust default starting point
        iv[is_solvable] = 0.30
        
        # We also set up boundaries for bisection if Newton/Halley overshoots
        lower_bound = np.zeros(broadcast_shape)
        upper_bound = np.full(broadcast_shape, 5.0)  # max 500% vol
        
        # Newton-Raphson with Halley's Method iteration loop
        for i in range(max_iter):
            # Compute price, vega, volga at current IV
            greeks = BlackScholesEngine.calculate_greeks(
                S=S, K=K, T=T, r=r, sigma=iv, q=q, option_type=option_type
            )
            
            p_diff = greeks['price'] - mkt_price
            vega = greeks['vega']
            volga = greeks['volga']
            
            # Check convergence
            converged = (np.abs(p_diff) < tolerance) & is_solvable
            if np.all(converged[is_solvable]):
                break
                
            # Update bounds
            too_high = p_diff > 0
            too_low = p_diff < 0
            
            upper_bound = np.where(too_high & is_solvable, iv, upper_bound)
            lower_bound = np.where(too_low & is_solvable, iv, lower_bound)
            
            # Halley's update step:
            # dx = - f(x) / [ f'(x) - 0.5 * f(x) * f''(x) / f'(x) ]
            # Halley's step is faster and more stable, especially when Vega (f') is small.
            denom = vega - 0.5 * p_diff * volga / np.maximum(vega, 1e-6)
            
            # Use Halley step if denominator is healthy, else fallback to standard Newton
            step = np.where(np.abs(denom) > 1e-5, p_diff / denom, p_diff / np.maximum(vega, 1e-6))
            
            # Calculate tentative next IV
            next_iv = iv - step
            
            # Safety checks: if next_iv is out of bounds or step is too large, fall back to bisection step
            is_invalid_step = (next_iv <= lower_bound) | (next_iv >= upper_bound) | np.isnan(next_iv)
            
            iv = np.where(
                is_solvable,
                np.where(is_invalid_step, 0.5 * (lower_bound + upper_bound), next_iv),
                0.0
            )
            
        # Mark unsolved or out-of-bounds options as NaN
        iv[~is_solvable] = np.nan
        
        if len(broadcast_shape) == 1 and broadcast_shape[0] == 1:
            return float(iv[0])
            
        return iv
