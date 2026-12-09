import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_array
from scipy.sparse.linalg import spsolve, gmres, LinearOperator, spilu
from numba import jit

from src.solver.mesh import Mesh
from src.solver.field import Fields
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
        log.configure_log(("step", "time", "continuity", "momentum", "temp"))

        A, A0, M, pinIdx = self._setup_preconditioners()

        momentum_res = 1.0

        while momentum_res > 1e-4:

            # Enfoce/update boundary conditions
            self._boundary_conditions(t) # requires a time step to check if there are periodic/time dependent functions in BC          

            # Predictor Step - pressure-free
            N1 = N(F.u, F.v)            # nonlinear operator evaluated for new time step
            N0 = N(F.u_old, F.v_old)    # nonlinear operator evaluated for previous timestep
            F.u_star = (dt/2) * (3 * N1[0] - N0[0]) + (dt/2) * (1/self.Re) * L(F.u + F.u_star) + F.u
            F.v_star = (dt/2) * (3 * N1[1] - N0[1]) + (dt/2) * (1/self.Re) * L(F.v + F.v_star) + F.v

            # Enforce u_star & v_star boundary conditions
            self._star_boundary_conditions()

            # Corrector Step
            phi, iters, continuity = self.poisson_solve(A, A0, M, pinIdx)

            # update from corrector 
            F.u = -dt * Gx(phi) + F.u_star
            F.v = -dt * Gy(phi) + F.v_star
            F.pressure += phi

            # residual calculations
            momentum_res, Tres = self._calc_residuals(F.u, F.u_old, F.v, F.v_old, F.T, F.T_old)

            # once updated for this step, copy them to old set for next time iteration
            F.u_old = F.u.copy()
            F.v_old = F.v.copy()
            # End of fraction step method
            # =================================


            if (t+dt)>tmax:
                t = tmax
            t += dt
            # print(t)
            print(momentum_res)

            step = round(t/dt)
            log.record(
                step=step,
                time=t,
                continuity=np.max(np.abs(continuity)),
                momentum = momentum_res,
                temp = Tres
            )

            # save_interval=100
            # if step % save_interval == 0:
        
        # end of while loop ========================================

        self.iomanager.snapshot(step, t, u=F.u, v=F.v, phi=phi, temperature=F.T)

        pass


    def poisson_solve(self, A, A0, M, pinIdx) -> np.ndarray:
        # assemble coeff. matrix from discretized poisson operator
        
        #TODO - to sparse format later, csc or csr
        ny, nx = self.fields.ny, self.fields.nx  # includes ghost layers
        pin = pinIdx

        divu = self.ops.divergence(self.fields.u_star, self.fields.v_star)
        divu = divu.reshape(ny, nx)[1:-1, 1:-1].ravel()
        b = (1/self.mesh.dt) * divu
        b_original = b.copy()
        self.x0 = None

        # Pin method for indeterminant systems, take middle row and pin pressure value to 0
        _b = b[pin].copy()
        b[pin] = 0
        

        b = np.asarray(b).reshape(-1)
        x, info = gmres(A, b, x0=self.x0, M=M, rtol=0.0, atol=1e-7)
        
        if info != 0:
            raise RuntimeError(f"Pressure GMRES did not converge: {info}")

        self.x0 = x

        solve_residual = b - A @ x
        original_residual = b_original - A0 @ x

        # print("GMRES residual max:", np.max(np.abs(solve_residual)))
        # print("original residual max:", np.max(np.abs(original_residual)))
        # print("original residual at pin:", original_residual[pin])

        ax = A @ x
        residual = b - ax

        rhs = b_original.reshape(self.ops.Ny-2, self.ops.Nx-2)[1:-1, 1:-1]

        # print("physical RHS sum:", b_original.sum())
        # print("physical RHS absolute sum:", np.abs(b_original).sum())

        # print("GMRES exit code:", exit_code)
        # print("max absolute residual:", np.linalg.norm(residual, ord=np.inf))

        continuity = self.mesh.dt * original_residual
        
        iters=0
        phi = np.pad(x.reshape(ny-2, nx-2), pad_width=1, mode="edge").ravel()
        return phi, iters, continuity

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

    def _star_boundary_conditions(self) -> None:

        ny = self.fields.ny
        nx = self.fields.nx

        self.fields.u_star = self.fields.u_star.reshape(ny, nx)
        self.fields.v_star = self.fields.v_star.reshape(ny, nx)

        self.fields.u_star[1:-1, 0]  =   -self.fields.u_star[1:-1, 1]    # left wall
        self.fields.u_star[1:-1, -1] =   -self.fields.u_star[1:-1, -2]   # right wall
        self.fields.v_star[0, 1:-1]  =   -self.fields.v_star[1, 1:-1]    # top wall
        self.fields.v_star[-1, 1:-1] =   -self.fields.v_star[-2, 1:-1]   # bottom wall


        self.fields.u_star = self.fields.u_star.reshape(ny*nx)
        self.fields.v_star = self.fields.v_star.reshape(ny*nx)

    def _setup_preconditioners(self):
        ny, nx = self.fields.ny, self.fields.nx  # includes ghost layers
        pin = (ny // 2) * nx + nx // 2

        A = self.ops.poisson().copy()
        A0 = A.copy()

        # Pin method for indeterminant systems, take middle row and pin pressure value to 0
        _A = A[pin, :].copy()
        A[pin, :] = 0.0
        A[:, pin] = 0.0
        A[pin, pin] = 1.0

        ilu = spilu(A.tocsc())
        M = LinearOperator(A.shape, matvec=ilu.solve, dtype=A.dtype)

        return A, A0, M, pin
        
    def _calc_residuals(self, u, uold, v, vold, T, Told):
        
        def physical(a):
            return a.reshape(self.fields.ny, self.fields.nx)[1:-1, 1:-1]
        

        du = physical(u) - physical(uold)
        dv = physical(v) - physical(vold)
        momentum_res = np.max(np.hypot(du, dv)) / self.mesh.dt

        #TODO
        Tres = 0

        return momentum_res, Tres