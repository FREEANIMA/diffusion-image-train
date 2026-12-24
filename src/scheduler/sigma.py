import numpy as np
import sympy as sp
from src.core import con

x = sp.symbols("x")
expr = sp.sympify(con.function_sigma) 
inv_fn = sp.lambdify(x, expr, modules="numpy") 

def sigma_scheduler(B: int) -> np.ndarray:
    u = np.random.rand(B)
    y = inv_fn(u)
    y = np.clip(y, con.low_sigma, con.high_sigma)
    return y.astype(np.float32)

def sample_sigma_scheduler(steps: int) -> np.ndarray:
    u = np.linspace(0.0, 1.0, steps + 1)
    y = inv_fn(u)
    y = np.clip(y, 0.0, 1.0)
    y = np.sort(y)[::-1].copy()
    y[0] = 1.0
    y[-1] = 0.0
    return y.astype(np.float32)