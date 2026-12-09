import io
import h5py
import argparse
import numpy as np
from numba import jit
from pathlib import Path
import matplotlib.pyplot as plt

# Local imports
from src.solver.utils               import *
from src.solver.mesh                import *
from src.solver.solver              import *
from src.solver.boundary_conditions import *

from src.render.outputManagers import IOManager
from src.render.plot import Plotter


def setup():
    parser = argparse.ArgumentParser(

    )
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--ny", type=int, default=32)
    parser.add_argument("--nz", type=int, default=32)
    parser.add_argument("--dt", type=float, default=1e-6)
    parser.add_argument("--t", type=float, default=10)
    parser.add_argument("--re", type=float, default=100)
    parser.add_argument("--ulid", type=float, default=1)
    parser.add_argument("--ord", type=int, default=2)
    parser.add_argument("--o", type=Path, default=Path.cwd() / "output", help="Output directory (default: ./output)")    # output folder

    # parser.add_argument("--tdiff", type=float, default=100.0)
    # parser.add_argument("--steps", type=int, default=10)
    # parser.add_argument("--mode", type=str, default="SPSOLVE")

    args = parser.parse_args()
    x = 1 # [m] 
    y = 1 # [m]
    z = 1 # [m]

    mesh: Mesh = Mesh(x, y, z, args.nx,args.ny, args.nz, args.dt)
    iomanager = IOManager(args.o)
    logger = LogManager(args.o / "diagnostics.csv", columns=None)

    vars = {
        "time":args.t,
        "Re": args.re,
        "order": args.ord,
        "ulid": args.ulid,
    }


    return mesh, iomanager, logger, vars



if __name__ == "__main__":

    mesh, iomanager, logger, vars = setup()
    plots = Plotter(iomanager.directory, mesh)
    operators = Operators(
        order=vars["order"],
        Nx=mesh.Nx,
        Ny=mesh.Ny,
        Nz=mesh.Nz,
        dx=mesh.dx,
        dy=mesh.dy,
        dz=mesh.dz
        )

    F = Fields(mesh.Nx+2, mesh.Ny+2)

    solver = Solver(
        mesh=mesh, 
        fields=F, 
        Re=vars["Re"],
        tmax=vars["time"], 
        ops=operators,
        ulid=vars["ulid"],
        io=iomanager,
        logger=logger
        )   

    solver.run()
    # fig, ax = plots.plot2DVector(F.u, F.v, "x", "y", "test")

    # fig, axes = plots.plot2DContour(
    #     {"Speed [m/s]": np.hypot(F.u, F.v), "Temperature [K]": F.T},
    #     "x [m]", "y [m]", "Thermal cavity",
    #     )

    u = F.u.reshape(F.ny, F.nx)[1:-1, 1:-1].copy()
    ny, nx = u.shape

    i0, i1 = (nx - 1) // 2, nx // 2  # middle columns
    j0, j1 = (ny - 1) // 2, ny // 2  # middle rows

    vertical_profile = u[:, i0:i1 + 1].mean(axis=1)[::-1]
    horizontal_profile = u[j0:j1 + 1, :].mean(axis=0)
    center_value = u[j0:j1 + 1, i0:i1 + 1].mean()

    fig, ax = plots.plot1DScalar(
        {
            "64 × 64": (np.linspace(0, 1, num=ny), vertical_profile),
            "Reference": (plots.ghia_data_yL, plots.ghia_data_u),
        },
        xlab="y [m]",
        ylab="u [m/s]",
        title="Vertical centerline velocity",
        dots='Reference'
    )

    plt.show()


    
