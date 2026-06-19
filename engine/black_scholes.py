import numpy as np
from scipy.special import ndtr

class BlackScholesEngine:
    """
    High-performance, vectorized pricing engine for European Options using the
    Black-Scholes-Merton model. Computes exact analytical prices and Greeks.
    Supports both scalar and array-like inputs, optimized for sub-millisecond execution.
    """

    @staticmethod
    def norm_pdf(x):
        """Standard normal probability density function (vectorized)."""
        return np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)

    @classmethod
    def calculate_greeks(cls, S, K, T, r, sigma, q=0.0, option_type='call'):
        """
        Computes the theoretical price and full suite of first, second, and third-order Greeks.
        
        Parameters:
        -----------
        S : float or np.ndarray
            Current stock price (spot)
        K : float or np.ndarray
            Strike price
        T : float or np.ndarray
            Time to maturity in years
        r : float or np.ndarray
            Risk-free interest rate (annualized, continuous)
        sigma : float or np.ndarray
            Volatility (annualized)
        q : float or np.ndarray, optional
            Dividend yield (annualized, continuous), default is 0.0
        option_type : str, 'call' or 'put'
            Type of contract, default is 'call'
            
        Returns:
        --------
        dict
            Dictionary containing price, delta, gamma, vega, theta, rho, and advanced Greeks:
            vanna, volga (vomma), charm, speed, color.
        """
        # Convert all inputs to numpy arrays for vectorization
        S = np.atleast_1d(np.array(S, dtype=float))
        K = np.atleast_1d(np.array(K, dtype=float))
        T = np.atleast_1d(np.array(T, dtype=float))
        r = np.atleast_1d(np.array(r, dtype=float))
        sigma = np.atleast_1d(np.array(sigma, dtype=float))
        q = np.atleast_1d(np.array(q, dtype=float))
        
        # Broadcast arrays to a common shape
        broadcast_shape = np.broadcast_shapes(S.shape, K.shape, T.shape, r.shape, sigma.shape, q.shape)
        S = np.broadcast_to(S, broadcast_shape).copy()
        K = np.broadcast_to(K, broadcast_shape).copy()
        T = np.broadcast_to(T, broadcast_shape).copy()
        r = np.broadcast_to(r, broadcast_shape).copy()
        sigma = np.broadcast_to(sigma, broadcast_shape).copy()
        q = np.broadcast_to(q, broadcast_shape).copy()
        
        # Initialize output arrays
        n_elements = S.size
        price = np.zeros(broadcast_shape)
        delta = np.zeros(broadcast_shape)
        gamma = np.zeros(broadcast_shape)
        vega = np.zeros(broadcast_shape)
        theta = np.zeros(broadcast_shape)
        rho = np.zeros(broadcast_shape)
        vanna = np.zeros(broadcast_shape)
        volga = np.zeros(broadcast_shape)
        charm = np.zeros(broadcast_shape)
        speed = np.zeros(broadcast_shape)
        color = np.zeros(broadcast_shape)
        
        # Identify valid, expired, and zero-volatility contracts
        is_expired = T <= 1e-6
        is_zero_vol = (sigma <= 1e-6) & (~is_expired)
        is_normal = (~is_expired) & (~is_zero_vol)
        
        # --- 1. Handle Expired Contracts (T -> 0) ---
        if np.any(is_expired):
            exp_S = S[is_expired]
            exp_K = K[is_expired]
            exp_r = r[is_expired]
            
            if option_type == 'call':
                price[is_expired] = np.maximum(exp_S - exp_K, 0.0)
                delta[is_expired] = np.where(exp_S > exp_K, 1.0, np.where(exp_S == exp_K, 0.5, 0.0))
            else:
                price[is_expired] = np.maximum(exp_K - exp_S, 0.0)
                delta[is_expired] = np.where(exp_S < exp_K, -1.0, np.where(exp_S == exp_K, -0.5, 0.0))
            
            # All other Greeks for expired options are zero (initialized to 0)
            
        # --- 2. Handle Zero Volatility Contracts (sigma -> 0) ---
        if np.any(is_zero_vol):
            zv_S = S[is_zero_vol]
            zv_K = K[is_zero_vol]
            zv_T = T[is_zero_vol]
            zv_r = r[is_zero_vol]
            zv_q = q[is_zero_vol]
            
            # Forward price
            F = zv_S * np.exp((zv_r - zv_q) * zv_T)
            discount = np.exp(-zv_r * zv_T)
            
            if option_type == 'call':
                price[is_zero_vol] = discount * np.maximum(F - zv_K, 0.0)
                delta[is_zero_vol] = np.where(F > zv_K, np.exp(-zv_q * zv_T), 0.0)
            else:
                price[is_zero_vol] = discount * np.maximum(zv_K - F, 0.0)
                delta[is_zero_vol] = np.where(F < zv_K, -np.exp(-zv_q * zv_T), 0.0)
                
            # All other Greeks are zero
            
        # --- 3. Handle Normal Pricing Cases ---
        if np.any(is_normal):
            n_S = S[is_normal]
            n_K = K[is_normal]
            n_T = T[is_normal]
            n_r = r[is_normal]
            n_sigma = sigma[is_normal]
            n_q = q[is_normal]
            
            # Pre-compute d1 and d2
            sqrt_T = np.sqrt(n_T)
            sigma_sqrt_T = n_sigma * sqrt_T
            
            d1 = (np.log(n_S / n_K) + (n_r - n_q + 0.5 * n_sigma**2) * n_T) / sigma_sqrt_T
            d2 = d1 - sigma_sqrt_T
            
            # Pre-compute CDF and PDF
            N_d1 = ndtr(d1)
            N_d2 = ndtr(d2)
            N_minus_d1 = ndtr(-d1)
            N_minus_d2 = ndtr(-d2)
            pdf_d1 = cls.norm_pdf(d1)
            
            # Exponential discount factors
            exp_qT = np.exp(-n_q * n_T)
            exp_rT = np.exp(-n_r * n_T)
            
            # Price
            if option_type == 'call':
                price[is_normal] = n_S * exp_qT * N_d1 - n_K * exp_rT * N_d2
            else:
                price[is_normal] = n_K * exp_rT * N_minus_d2 - n_S * exp_qT * N_minus_d1
                
            # Delta (First-Order)
            if option_type == 'call':
                delta[is_normal] = exp_qT * N_d1
            else:
                delta[is_normal] = -exp_qT * N_minus_d1
                
            # Gamma (Second-Order)
            gamma_val = (pdf_d1 * exp_qT) / (n_S * sigma_sqrt_T)
            gamma[is_normal] = gamma_val
            
            # Vega (First-Order)
            vega_val = n_S * exp_qT * sqrt_T * pdf_d1
            vega[is_normal] = vega_val
            
            # Theta (First-Order)
            theta_term1 = - (n_S * exp_qT * pdf_d1 * n_sigma) / (2.0 * sqrt_T)
            if option_type == 'call':
                theta_term2 = n_q * n_S * exp_qT * N_d1 - n_r * n_K * exp_rT * N_d2
                theta[is_normal] = theta_term1 + theta_term2
            else:
                theta_term2 = - n_q * n_S * exp_qT * N_minus_d1 + n_r * n_K * exp_rT * N_minus_d2
                theta[is_normal] = theta_term1 + theta_term2
                
            # Rho (First-Order)
            if option_type == 'call':
                rho[is_normal] = n_K * n_T * exp_rT * N_d2
            else:
                rho[is_normal] = -n_K * n_T * exp_rT * N_minus_d2
                
            # Vanna (Second-Order)
            vanna[is_normal] = -exp_qT * pdf_d1 * (d2 / n_sigma)
            
            # Volga / Vomma (Second-Order)
            volga[is_normal] = vega_val * (d1 * d2) / n_sigma
            
            # Charm (Second-Order)
            if option_type == 'call':
                charm[is_normal] = n_q * exp_qT * N_d1 - exp_qT * pdf_d1 * (2.0 * (n_r - n_q) * n_T - d2 * sigma_sqrt_T) / (2.0 * n_T * sigma_sqrt_T)
            else:
                charm[is_normal] = -n_q * exp_qT * N_minus_d1 - exp_qT * pdf_d1 * (2.0 * (n_r - n_q) * n_T - d2 * sigma_sqrt_T) / (2.0 * n_T * sigma_sqrt_T)
                
            # Speed (Third-Order)
            speed[is_normal] = - (gamma_val / n_S) * (d1 / sigma_sqrt_T + 1.0)
            
            # Color (Third-Order)
            color[is_normal] = - gamma_val * (n_q + (n_r - n_q) * d1 / sigma_sqrt_T + (1.0 + d1 * d2) / (2.0 * n_T))
            
        # Return scalars if inputs were scalar, else numpy arrays
        if len(broadcast_shape) == 1 and broadcast_shape[0] == 1:
            return {
                'price': float(price[0]),
                'delta': float(delta[0]),
                'gamma': float(gamma[0]),
                'vega': float(vega[0]),
                'theta': float(theta[0]),
                'rho': float(rho[0]),
                'vanna': float(vanna[0]),
                'volga': float(volga[0]),
                'charm': float(charm[0]),
                'speed': float(speed[0]),
                'color': float(color[0])
            }
        
        return {
            'price': price,
            'delta': delta,
            'gamma': gamma,
            'vega': vega,
            'theta': theta,
            'rho': rho,
            'vanna': vanna,
            'volga': volga,
            'charm': charm,
            'speed': speed,
            'color': color
        }
