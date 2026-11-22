import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class Fields:
    
    N: int
    shape = (N, 1) # row vector of solutions
    u: np.ndarray(shape)
    v: np.ndarray(shape)
    u_star: np.ndarray(shape)
    v_star: np.ndarray(shape)
    ppressure: np.ndarray(shape)

    dudx: np.ndarray(shape)
    dudy: np.ndarray(shape)
    dvdx: np.ndarray(shape)
    dvdy: np.ndarray(shape)

    