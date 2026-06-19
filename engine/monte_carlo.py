import numpy as np

class MonteCarloEngine:
    """
    High-performance, vectorized Monte Carlo Option Pricing Engine.
    Supports European, Asian (arithmetic/geometric average), and Barrier options.
    Implements Antithetic Variates for variance reduction and numerical stability.
    """

    @classmethod
    def pricing_and_greeks(cls, S, K, T, r, sigma, q=0.0, option_type='call', 
                           option_style='european', barrier_level=None, barrier_type=None,
                           num_paths=20000, num_steps=100, seed=42):
        """
        Prices options and computes Delta and Vega using Monte Carlo simulation.
        Uses Antithetic Variates for high accuracy and variance reduction.
        
        Parameters:
        -----------
        S : float
            Current stock price (spot)
        K : float
            Strike price
        T : float
            Time to maturity in years
        r : float
            Risk-free interest rate
        sigma : float
            Volatility
        q : float
            Dividend yield
        option_type : str, 'call' or 'put'
            Option type
        option_style : str, 'european', 'asian_arithmetic', 'asian_geometric', 'barrier'
            Option style / contract type
        barrier_level : float, optional
            Barrier price for barrier options
        barrier_type : str, optional
            'up_and_out', 'up_and_in', 'down_and_out', 'down_and_in'
            
        Returns:
        --------
        dict
            Dictionary containing estimated price, standard error, Delta, and Vega.
        """
        np.random.seed(seed)
        
        dt = T / num_steps
        sqrt_dt = np.sqrt(dt)
        half_paths = num_paths // 2
        
        # Precompute constants
        drift = (r - q - 0.5 * sigma**2) * dt
        vol_factor = sigma * sqrt_dt
        
        # Generate standard normal random numbers
        # Shape: (num_steps, half_paths)
        Z = np.random.standard_normal((num_steps, half_paths))
        
        # Create antithetic paths to reduce variance
        Z_full = np.concatenate([Z, -Z], axis=1) # Shape: (num_steps, num_paths)
        
        # Generate simulated asset price paths
        # S_paths shape: (num_steps + 1, num_paths)
        S_paths = np.zeros((num_steps + 1, num_paths))
        S_paths[0, :] = S
        
        # Simulate path step-by-step
        for t in range(num_steps):
            S_paths[t + 1, :] = S_paths[t, :] * np.exp(drift + vol_factor * Z_full[t, :])
            
        discount = np.exp(-r * T)
        is_call = (option_type.lower() == 'call')
        
        # Determine payoff based on option style
        if option_style == 'european':
            # Payoff is based on final price S_paths[-1, :]
            S_final = S_paths[-1, :]
            if is_call:
                payoffs = np.maximum(S_final - K, 0.0)
            else:
                payoffs = np.maximum(K - S_final, 0.0)
                
        elif option_style == 'asian_arithmetic':
            # Payoff is based on arithmetic average of the path (including spot S)
            S_avg = np.mean(S_paths, axis=0)
            if is_call:
                payoffs = np.maximum(S_avg - K, 0.0)
            else:
                payoffs = np.maximum(K - S_avg, 0.0)
                
        elif option_style == 'asian_geometric':
            # Payoff is based on geometric average of the path
            S_avg = np.exp(np.mean(np.log(S_paths), axis=0))
            if is_call:
                payoffs = np.maximum(S_avg - K, 0.0)
            else:
                payoffs = np.maximum(K - S_avg, 0.0)
                
        elif option_style == 'barrier':
            if barrier_level is None or barrier_type is None:
                raise ValueError("Barrier level and barrier type must be provided for barrier options.")
            
            S_final = S_paths[-1, :]
            max_prices = np.max(S_paths, axis=0)
            min_prices = np.min(S_paths, axis=0)
            
            # Base vanilla payoff
            if is_call:
                vanilla_payoff = np.maximum(S_final - K, 0.0)
            else:
                vanilla_payoff = np.maximum(K - S_final, 0.0)
                
            payoffs = vanilla_payoff.copy()
            
            # Apply barrier conditions
            if barrier_type == 'up_and_out':
                # Knocked out if price ever went above barrier_level
                payoffs[max_prices >= barrier_level] = 0.0
            elif barrier_type == 'up_and_in':
                # Knocked in only if price went above barrier_level
                payoffs[max_prices < barrier_level] = 0.0
            elif barrier_type == 'down_and_out':
                # Knocked out if price went below barrier_level
                payoffs[min_prices <= barrier_level] = 0.0
            elif barrier_type == 'down_and_in':
                # Knocked in only if price went below barrier_level
                payoffs[min_prices > barrier_level] = 0.0
            else:
                raise ValueError(f"Unknown barrier type: {barrier_type}")
                
        else:
            raise ValueError(f"Unknown option style: {option_style}")
            
        # Discounted payoffs
        discounted_payoffs = discount * payoffs
        price = np.mean(discounted_payoffs)
        std_err = np.std(discounted_payoffs) / np.sqrt(num_paths)
        
        # --- Estimating Greeks via Finite Difference (Stable Bump-and-Reprice) ---
        # Bump Spot for Delta
        bump_S = 1e-4 * S
        S_paths_bumped = S_paths * (1.0 + 1e-4)
        
        if option_style == 'european':
            S_final_bumped = S_paths_bumped[-1, :]
            payoffs_bumped = np.maximum(S_final_bumped - K, 0.0) if is_call else np.maximum(K - S_final_bumped, 0.0)
        elif option_style == 'asian_arithmetic':
            S_avg_bumped = np.mean(S_paths_bumped, axis=0)
            payoffs_bumped = np.maximum(S_avg_bumped - K, 0.0) if is_call else np.maximum(K - S_avg_bumped, 0.0)
        elif option_style == 'asian_geometric':
            S_avg_bumped = np.exp(np.mean(np.log(S_paths_bumped), axis=0))
            payoffs_bumped = np.maximum(S_avg_bumped - K, 0.0) if is_call else np.maximum(K - S_avg_bumped, 0.0)
        elif option_style == 'barrier':
            S_final_bumped = S_paths_bumped[-1, :]
            max_prices_bumped = np.max(S_paths_bumped, axis=0)
            min_prices_bumped = np.min(S_paths_bumped, axis=0)
            vanilla_bumped = np.maximum(S_final_bumped - K, 0.0) if is_call else np.maximum(K - S_final_bumped, 0.0)
            payoffs_bumped = vanilla_bumped.copy()
            if barrier_type == 'up_and_out':
                payoffs_bumped[max_prices_bumped >= barrier_level] = 0.0
            elif barrier_type == 'up_and_in':
                payoffs_bumped[max_prices_bumped < barrier_level] = 0.0
            elif barrier_type == 'down_and_out':
                payoffs_bumped[min_prices_bumped <= barrier_level] = 0.0
            elif barrier_type == 'down_and_in':
                payoffs_bumped[min_prices_bumped > barrier_level] = 0.0
                
        price_bumped_S = np.mean(discount * payoffs_bumped)
        delta = (price_bumped_S - price) / bump_S
        
        # Bump Volatility for Vega
        bump_vol = 1e-4
        drift_bumped = (r - q - 0.5 * (sigma + bump_vol)**2) * dt
        vol_factor_bumped = (sigma + bump_vol) * sqrt_dt
        
        S_paths_vol_bumped = np.zeros_like(S_paths)
        S_paths_vol_bumped[0, :] = S
        for t in range(num_steps):
            S_paths_vol_bumped[t + 1, :] = S_paths_vol_bumped[t, :] * np.exp(drift_bumped + vol_factor_bumped * Z_full[t, :])
            
        if option_style == 'european':
            S_final_vol = S_paths_vol_bumped[-1, :]
            payoffs_vol = np.maximum(S_final_vol - K, 0.0) if is_call else np.maximum(K - S_final_vol, 0.0)
        elif option_style == 'asian_arithmetic':
            S_avg_vol = np.mean(S_paths_vol_bumped, axis=0)
            payoffs_vol = np.maximum(S_avg_vol - K, 0.0) if is_call else np.maximum(K - S_avg_vol, 0.0)
        elif option_style == 'asian_geometric':
            S_avg_vol = np.exp(np.mean(np.log(S_paths_vol_bumped), axis=0))
            payoffs_vol = np.maximum(S_avg_vol - K, 0.0) if is_call else np.maximum(K - S_avg_vol, 0.0)
        elif option_style == 'barrier':
            S_final_vol = S_paths_vol_bumped[-1, :]
            max_prices_vol = np.max(S_paths_vol_bumped, axis=0)
            min_prices_vol = np.min(S_paths_vol_bumped, axis=0)
            vanilla_vol = np.maximum(S_final_vol - K, 0.0) if is_call else np.maximum(K - S_final_vol, 0.0)
            payoffs_vol = vanilla_vol.copy()
            if barrier_type == 'up_and_out':
                payoffs_vol[max_prices_vol >= barrier_level] = 0.0
            elif barrier_type == 'up_and_in':
                payoffs_vol[max_prices_vol < barrier_level] = 0.0
            elif barrier_type == 'down_and_out':
                payoffs_vol[min_prices_vol <= barrier_level] = 0.0
            elif barrier_type == 'down_and_in':
                payoffs_vol[min_prices_vol > barrier_level] = 0.0
                
        price_bumped_vol = np.mean(discount * payoffs_vol)
        vega = (price_bumped_vol - price) / bump_vol
        
        return {
            'price': price,
            'std_error': std_err,
            'delta': delta,
            'vega': vega
        }
