import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_array
from scipy.sparse.linalg import spsolve
from numba import jit

from src.solver.mesh import Mesh
from src.solver.field import Fields
from src.solver.utils import check_rank
from src.solver.energy import EnergyModule
from src.solver.operators import Operators
from src.solver.boundary_conditions import *        # explicitly import later
from src.render.outputManagers import IOManager, LogManager

class Solver:

    def __init__(
        self,
        mesh: Mesh,
        fields: Fields,
        Re: float,
        tmax: float,
        ops: Operators,
        ulid: float,
        io: IOManager,
        logger: LogManager
        

    ):

        self.mesh = mesh
        self.fields = fields
        self.Re = Re
        self.tmax = tmax
        self.ops = ops
        self.ulid = ulid
        self.iomanager = io
        self.logger = logger

        pass

    def run(self) -> None:
        """
        This method executes the fractional step method with a pressure-free prediction
        on the provided computational domain until tmax. 
        """
        t = 0.0
        F = self.fields
        tmax = self.tmax
        dt = self.mesh.dt
        Gx = self.ops.gradx
        Gy = self.ops.grady
        L = self.ops.linear
        N = self.ops.nonlinear

        log = self.logger
        log.configure_log(("step", "time", "continuity"))

        while t < tmax:

            # Enfoce/update boundary conditions
            self._boundary_conditions(t) # requires a time step to check if there are periodic/time dependent functions in BC          


            # Predictor Step - pressure-free
            N1 = N(F.u, F.v)            # nonlinear operator evaluated for new time step
            N0 = N(F.u_old, F.v_old)    # nonlinear operator evaluated for previous timestep
            F.u_star = (dt/2) * (3 * N1[0] - N0[0]) + (dt/2) * (1/self.Re) * L(F.u + F.u_star) + F.u
            F.v_star = (dt/2) * (3 * N1[1] - N0[1]) + (dt/2) * (1/self.Re) * L(F.v + F.v_star) + F.v

            # Corrector Step
            phi, iters, continuity = self.poisson_solve()

            # update from corrector 
            F.u = -dt * Gx(phi) + F.u_star
            F.v = -dt * Gy(phi) + F.v_star
            F.pressure += phi

            F.u_old = F.u.copy() #do these need to be above corrector update
            F.v_old = F.v.copy()


            if (t+dt)>tmax:
                t = tmax
            t += dt

            step= round(t/tmax)
            log.record(
                step=step,
                time=t,
                continuity=np.max(np.abs(continuity)),
            )

            save_interval=10
            if step % save_interval == 0:
                self.iomanager.snapshot(step, t, u=F.u, v=F.v, phi=phi, temperature=F.T)
 


    def poisson_solve(self, atol = 1e-6) -> np.ndarray:
        # assemble coeff. matrix from discretized poisson operator
        
        #TODO - to sparse format later, csc or csr
        A = self.ops.poisson().copy()
        x = np.zeros_like(A)
        b = (1/self.mesh.dt) * self.ops.divergence(self.fields.u_star, self.fields.v_star)

        # res = 1.0
        # res = b - A @ x

        # Pin method for indeterminant systems, take middle row and pin pressure value to 0
        mid = round(np.size(A, axis=0)/2)
        A[mid, :] = 0
        A[mid, mid] = 1
        b[mid] = 0
        

        x = spsolve(A, b) # use direct solving from scipy for now
                        # TODO - implement iterative solving with tolerance and iter limits

        # check_rank(self.fields.pressure)

        iters=0
        continuity = b - self.mesh.dt * self.ops.linear(x)
        return x, iters, continuity


    def _boundary_conditions(self, time: float) -> None:
        # This function will update the boundary conditions at a given time. This function will mostly
        # be hard-coded for the problem at hand

        # reshape the variables into grid-like form for simple slicing
        f = self.fields
        ufield = f.u.reshape(f.ny, f.nx)
        vfield = f.v.reshape(f.ny, f.nx)

        ufield[0, :]    = self.ulid
        ufield[-1, :]   = 0
        ufield[:, 0]    = 0
        ufield[:, -1]   = 0

        vfield[0, :]    = 0
        vfield[-1, :]   = 0
        vfield[:, 0]    = 0
        vfield[:, -1]   = 0

        #TODO implement temperature fields 
        


