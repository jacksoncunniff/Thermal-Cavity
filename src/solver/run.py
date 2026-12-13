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
    parser.add_argument("--pr", type=float, default=0.71)
    parser.add_argument("--gr", type=float, default=1e5)
    parser.add_argument("--ulid", type=float, default=1)
    parser.add_argument("--ord", type=int, default=2)
    parser.add_argument("--o", type=Path, default=Path.cwd() / "output", help="Output directory (default: ./output)")    # output folder
    # parser.add_argument("--f", type=str, default="runtest", help="Output name (default: runtest)")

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
        "Pr":args.pr,
        "Gr":args.gr,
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
        Gr=vars["Gr"],
        Pr=vars["Pr"],
        tmax=vars["time"], 
        ops=operators,
        ulid=vars["ulid"],
        io=iomanager,
        logger=logger
        )   

    solver.run()



    
