import numpy as np

from dataclasses import dataclass
import numpy as np
import scipy.sparse as sps
from scipy.linalg import inv
from scipy.sparse.linalg import gmres, LinearOperator

from src.solver.mesh import Mesh
from src.solver.field import Fields
from src.solver.operators import Operators

"""
This file is to create the energy solve module that will feed into the overall solve loop.

The governing equation is outlined in ~/notebooks/thermal_module.ipynb

"""


class EnergyModule:

    def __init__(
    
    self,    
    fields: Fields,
    mesh: Mesh,
    Re: float,
    Pr: float,
    ops: Operators
    
    ):
        self.fields = fields
        self.mesh = mesh
        self.Re = Re
        self.Pr = Pr
        self.ops = ops
        self.M = None
        self.L = None
        self.R = None
        self.T0 = None
        self.physical_mask = np.pad(np.ones((self.fields.ny - 2, self.fields.nx - 2), dtype=bool), 1, constant_values=False).ravel()


    def solve(self):
        if self.M is None:
            self.L, self.M, self.R, self.b0 = self._coeffMatrices()
            self.T0 = self.fields.T

        # ========
        self.boundary_conditions()
        self.fields.T_old = self.fields.T.copy()
        
        # setup LHS/RHS matrices
        adv = self._advective_term().multiply(self.physical_mask[:, None]).tocsr()
        lhs = self.L + adv
        b = (self.R - adv) @ self.fields.T_old
        b[~self.physical_mask] = self.b0[~self.physical_mask] 

        
        T, info = gmres(lhs, b, x0=self.fields.T_old, M=self.M, rtol=0.0, atol=1e-7) 
        if info != 0:
            raise RuntimeError(f"Temperature GMRES did not converge: {info}")

        # print(f"Tmax ={np.max(T)}")
        self.fields.T = T

        residual = b - lhs @ T
        residual = np.max(np.abs(residual))


        return residual


    def _apply_temperature_bc_rows(self, lhs, b):
        ny, nx = self.fields.ny, self.fields.nx  # includes one ghost layer
        idx = np.arange(ny * nx).reshape(ny, nx)  # same C order as T.ravel()

        A = lhs.tolil(copy=True)
        b = np.asarray(b, dtype=float).ravel().copy()

        # Each row imposes T_ghost + coefficient * T_adjacent = wall_rhs.
        walls = (
            (idx[0, 1:-1],  idx[1, 1:-1],  +1.0, 2.0),  # top: T_wall = 1
            (idx[-1, 1:-1], idx[-2, 1:-1], +1.0, 0.0),  # bottom: T_wall = 0
            (idx[:, 0],     idx[:, 1],     -1.0, 0.0),  # insulated left
            (idx[:, -1],    idx[:, -2],    -1.0, 0.0),  # insulated right
        )

        for ghosts, adjacent, coefficient, wall_rhs in walls:
            for ghost, interior in zip(ghosts, adjacent):
                A[ghost, :] = 0.0
                A[ghost, ghost] = 1.0
                A[ghost, interior] = coefficient
                b[ghost] = wall_rhs

        return A.tocsr(), b

    def boundary_conditions(self):

        T = self.fields.T
        nx = self.fields.nx
        ny = self.fields.ny
        n = nx * ny

        Tfield = T.reshape((ny, nx))

        # dirichlet BC top and bottom
        Tfield[0, 1:-1] = 2 * 1.0 - Tfield[1, 1:-1]
        Tfield[-1, 1:-1] = 2 * 0.0 - Tfield[-2, 1:-1]

        # homogeneous neumann BC left and right
        Tfield[1:-1, 0] = Tfield[1:-1, 1]
        Tfield[1:-1, -1] = Tfield[1:-1, -2]

        T = Tfield.ravel().copy()

    def _coeffMatrices(self):
        dx = self.mesh.dx
        k = self.mesh.dt
        dy = self.mesh.dy
        Pr = self.Pr
        Re = self.Re
        Pe = Pr * Re
        u = self.fields.u
        v = self.fields.v
        nx = self.fields.nx # has ghost cells built-in
        ny = self.fields.ny # has ghost cells built-in

        Dx = self.ops.Dx
        Dxx = self.ops.Dxx
        Dy = self.ops.Dy
        Dyy = self.ops.Dyy

        I = sps.eye_array(m=nx*ny)

        L = I - (k/2) * (Dxx/Pe) - (k/2) * (Dyy/Pe) 
        R = I + (k/2) * (Dxx/Pe) + (k/2) * (Dyy/Pe)  

        # ILU Factorized lhs_diffusion
        ilu = sps.linalg.spilu(L.tocsc())
        
        # preconditioner to try
        M = LinearOperator(L.shape, matvec=ilu.solve, dtype=L.dtype)
        # M = inv(M)

        b0 = R @ self.fields.T
        L, b0 = self._apply_temperature_bc_rows(L, b0)

        return L, M, R, b0

    
    def _advective_term(self):
        k = self.mesh.dt
        u = self.fields.u
        v = self.fields.v
        nx = self.fields.nx # has ghost cells built-in
        ny = self.fields.ny # has ghost cells built-in
        n = nx * ny

        Dx = self.ops.Dx
        Dy = self.ops.Dy
        U = sps.diags_array([u], offsets=[0], shape=(n,n), format='csr')
        V = sps.diags_array([v], offsets=[0], shape=(n,n), format='csr')
       
        return (k/2) * (U @ Dx + V @ Dy) 




    def getNusseltNumber() -> Tuple(float, float):
        """Function to calculate and return the local nusselt number along the cavity lid and bottom.
        The local nusselt number is calculated as the average of dT/dy over y=1 or y=0 over the [0,1]
        interval for the lid and bottom boundaries

        Args:
            None - reads current temperature state from parent class

        Returns:
            Tuple(float, float): returns the local nusselt numbers of the top and bottom walls 
             for the cavity in order: (Nu_top, Nu_bottom)
        """        

        return 0.0,  0.0

    