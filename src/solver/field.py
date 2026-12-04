import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class Fields:
    
    N: int                                              # number of grid points (Nx * Ny)
    shape = (N, 1)                                      # row vector of solutions
    u: np.ndarray(shape) = np.zeros(shape)              # initialize velocities to 0
    v: np.ndarray(shape) = np.zeros(shape)
    u_star: np.ndarray(shape) = np.zeros(shape)
    v_star: np.ndarray(shape) = np.zeros(shape)
    ppressure: np.ndarray(shape) = np.zeros(shape)      # initialize pressure to 0

    dudx: np.ndarray(shape) = np.zeros(shape)
    dudy: np.ndarray(shape) = np.zeros(shape)
    dvdx: np.ndarray(shape) = np.zeros(shape)
    dvdy: np.ndarray(shape) = np.zeros(shape)

    T: np.ndarray(shape) = np.ones(shape) * 300         # Initialize to 300K
