import io
from pathlib import Path
import argparse
from numba import jit
import h5py

# Local imports
from utils                  import *
from mesh                   import *
from momentum               import *
from boundary_conditions    import *

def setup():
    parser = argparse.ArgumentParser(

    )
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--ny", type=int, default=32)
    parser.add_argument("--nz", type=int, default=32)
    parser.add_argument("--dt", type=float, default=1e-6)
    parser.add_argument("--re", type=int, default=100)
    parser.add_argument("--tdiff", type=float, default=100.0)
    parser.add_argument("--o", type=str, default="results/")    # output folder

    # parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--mode", type=str, default="SPSOLVE")

    args = parser.parse_args()
    x = 1 # [m] 
    y = 1 # [m]
    z = 1 # [m]
    # steps = args.steps
    mesh: Mesh = Mesh(x, y, z, args.nx,args.ny, args.nz, args.dt)

    return mesh



if __name__ == "__main__":

    # vars = setup()
    # print(f"Mesh size:  {vars.Nx}")
    save_data("test")

    pass