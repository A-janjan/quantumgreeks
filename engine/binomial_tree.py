import numpy as np
try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

# High-performance JIT-compiled binomial tree core
def _binomial_tree_core_numpy(S, K, T, r, sigma, q, N, is_american, is_call):
    """Pure NumPy fallback for Binomial Option Pricing."""
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)

    # Asset price at the final step N
    j = np.arange(N + 1)
    S_N = S * (u ** j) * (d ** (N - j))

    # Option values at the final step
    if is_call:
        V = np.maximum(S_N - K, 0.0)
    else:
        V = np.maximum(K - S_N, 0.0)

    # To calculate Greeks, we need to save the tree states at step 2 and step 1
    V_1 = np.zeros(2)
    V_2 = np.zeros(3)

    # Backward induction
    for i in range(N - 1, -1, -1):
        V_next = disc * (p * V[1:] + (1.0 - p) * V[:-1])
        
        if is_american:
            # Asset prices at step i
            j_i = np.arange(i + 1)
            S_i = S * (u ** j_i) * (d ** (i - j_i))
            if is_call:
                V = np.maximum(S_i - K, V_next)
            else:
                V = np.maximum(K - S_i, V_next)
        else:
            V = V_next

        # Save states for Greeks
        if i == 2:
            V_2 = V.copy()
        elif i == 1:
            V_1 = V.copy()

    V_0 = V[0]
    return V_0, V_1, V_2, u, d, dt

if HAS_NUMBA:
    @njit(cache=True)
    def _binomial_tree_core_numba(S, K, T, r, sigma, q, N, is_american, is_call):
        """JIT-compiled Binomial Option Pricing Core for high-performance."""
        dt = T / N
        u = np.exp(sigma * np.sqrt(dt))
        d = 1.0 / u
        p = (np.exp((r - q) * dt) - d) / (u - d)
        disc = np.exp(-r * dt)

        # Asset price at final step
        S_N = np.zeros(N + 1)
        for j in range(N + 1):
            S_N[j] = S * (u ** j) * (d ** (N - j))

        # Option values at final step
        V = np.zeros(N + 1)
        if is_call:
            for j in range(N + 1):
                V[j] = max(S_N[j] - K, 0.0)
        else:
            for j in range(N + 1):
                V[j] = max(K - S_N[j], 0.0)

        V_1 = np.zeros(2)
        V_2 = np.zeros(3)

        # Step backward in time
        for i in range(N - 1, -1, -1):
            V_next = np.zeros(i + 1)
            for j in range(i + 1):
                hold_val = disc * (p * V[j + 1] + (1.0 - p) * V[j])
                if is_american:
                    S_ij = S * (u ** j) * (d ** (i - j))
                    intrinsic = (S_ij - K) if is_call else (K - S_ij)
                    V_next[j] = max(intrinsic, hold_val)
                else:
                    V_next[j] = hold_val
            V = V_next

            if i == 2:
                for j in range(3):
                    V_2[j] = V[j]
            elif i == 1:
                for j in range(2):
                    V_1[j] = V[j]

        return V[0], V_1, V_2, u, d, dt

class BinomialTreeEngine:
    """
    High-performance binomial option pricing engine for American and European options.
    Implements Cox-Ross-Rubinstein lattice and extracts Price, Delta, Gamma, and Theta
    efficiently from a single tree execution to achieve sub-5ms performance.
    """

    @staticmethod
    def pricing_and_greeks(S, K, T, r, sigma, q=0.0, N=150, option_type='call', exercise_style='american'):
        """
        Calculates price and Greeks (Delta, Gamma, Theta) of an American or European option
        using a single binomial tree.
        """
        if T <= 1e-4:
            # For extremely short maturity, return intrinsic value and immediate exercise Greeks
            intrinsic = max(S - K, 0.0) if option_type == 'call' else max(K - S, 0.0)
            delta = 1.0 if (option_type == 'call' and S > K) else (-1.0 if (option_type == 'put' and S < K) else 0.0)
            return {
                'price': intrinsic,
                'delta': delta,
                'gamma': 0.0,
                'theta': 0.0,
                'vega': 0.0,
                'rho': 0.0
            }

        if sigma <= 1e-4:
            sigma = 1e-4  # Avoid division by zero in tree parameter calculations

        is_american = (exercise_style.lower() == 'american')
        is_call = (option_type.lower() == 'call')

        # Run core tree algorithm
        if HAS_NUMBA:
            try:
                V_0, V_1, V_2, u, d, dt = _binomial_tree_core_numba(
                    float(S), float(K), float(T), float(r), float(sigma), float(q), int(N), is_american, is_call
                )
            except Exception:
                V_0, V_1, V_2, u, d, dt = _binomial_tree_core_numpy(
                    float(S), float(K), float(T), float(r), float(sigma), float(q), int(N), is_american, is_call
                )
        else:
            V_0, V_1, V_2, u, d, dt = _binomial_tree_core_numpy(
                float(S), float(K), float(T), float(r), float(sigma), float(q), int(N), is_american, is_call
            )

        # Extract Greeks
        # Level 1 values: V_1[1] (up), V_1[0] (down)
        # S_1 values: S*u, S*d
        S_up = S * u
        S_down = S * d
        delta = (V_1[1] - V_1[0]) / (S_up - S_down)

        # Level 2 values: V_2[2] (up-up), V_2[1] (up-down), V_2[0] (down-down)
        # S_2 values: S*u^2, S (since u*d = 1), S*d^2
        S_uu = S * (u**2)
        S_ud = S  # u * d = 1
        S_dd = S * (d**2)

        delta_up = (V_2[2] - V_2[1]) / (S_uu - S_ud)
        delta_down = (V_2[1] - V_2[0]) / (S_ud - S_dd)
        gamma = (delta_up - delta_down) / (0.5 * (S_uu - S_dd))

        # Theta (using central finite difference from step 2 to step 0)
        theta = (V_2[1] - V_0) / (2.0 * dt)

        # Numerical Greeks for Vega and Rho since they are cross-tree Greeks
        # Run a small bumped tree for Vega
        bump_vol = 1e-4
        if HAS_NUMBA:
            try:
                V_0_bump, _, _, _, _, _ = _binomial_tree_core_numba(
                    float(S), float(K), float(T), float(r), float(sigma + bump_vol), float(q), int(N), is_american, is_call
                )
            except Exception:
                V_0_bump, _, _, _, _, _ = _binomial_tree_core_numpy(
                    float(S), float(K), float(T), float(r), float(sigma + bump_vol), float(q), int(N), is_american, is_call
                )
        else:
            V_0_bump, _, _, _, _, _ = _binomial_tree_core_numpy(
                float(S), float(K), float(T), float(r), float(sigma + bump_vol), float(q), int(N), is_american, is_call
            )
        vega = (V_0_bump - V_0) / bump_vol

        # Run a small bumped tree for Rho
        bump_r = 1e-4
        if HAS_NUMBA:
            try:
                V_0_r_bump, _, _, _, _, _ = _binomial_tree_core_numba(
                    float(S), float(K), float(T), float(r + bump_r), float(sigma), float(q), int(N), is_american, is_call
                )
            except Exception:
                V_0_r_bump, _, _, _, _, _ = _binomial_tree_core_numpy(
                    float(S), float(K), float(T), float(r + bump_r), float(sigma), float(q), int(N), is_american, is_call
                )
        else:
            V_0_r_bump, _, _, _, _, _ = _binomial_tree_core_numpy(
                float(S), float(K), float(T), float(r + bump_r), float(sigma), float(q), int(N), is_american, is_call
            )
        rho = (V_0_r_bump - V_0) / bump_r

        return {
            'price': V_0,
            'delta': delta,
            'gamma': gamma,
            'theta': theta,
            'vega': vega,
            'rho': rho
        }
