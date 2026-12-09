import numpy as np
from dataclasses import dataclass

# @dataclass(frozen=True)
@dataclass
class Fields:
    
    nx: int
    ny: int

    def __post_init__(self):
        N = self.nx * self.ny                                  # number of grid points (Nx * Ny)
        shape = (N, )
        self.u: np.ndarray = np.zeros(shape)              # initialize velocities to 0
        self.v: np.ndarray = np.zeros(shape)
        self.u_old: np.ndarray = np.zeros(shape)              # initialize velocities to 0
        self.v_old: np.ndarray = np.zeros(shape)

        self.u_star: np.ndarray = np.zeros(shape)
        self.v_star: np.ndarray = np.zeros(shape)
        self.uface: np.ndarray = np.zeros(((self.nx-1)*self.ny, 1))
        self.vface: np.ndarray = np.zeros(((self.ny-1)*self.nx, 1))
        self.pressure: np.ndarray = np.zeros(shape)      # initialize pressure to 0

        self.dudx: np.ndarray = np.zeros(shape)
        self.dudy: np.ndarray = np.zeros(shape)
        self.dvdx: np.ndarray = np.zeros(shape)
        self.dvdy: np.ndarray = np.zeros(shape)

        self.T: np.ndarray = np.ones(shape) * 300         # Initialize to 300K
        self.T_old: np.ndarray = np.ones(shape) * 300         # Initialize to 300K

