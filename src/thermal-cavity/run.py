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
    # parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--mode", type=str, default="SPSOLVE")

    args = parser.parse_args()
    x = 1 # [m] 
    y = 1 # [m]
    z = 1 # [m]
    # steps = args.steps
    mesh: Mesh = Mesh(x, y, z, args.nx,args.ny, args.nz, args.dt)

    return mesh


def run():
    

    pass

def save_data(fileName: str):
    
    project_dir = str(Path(__file__).parent.parent.parent)
    savePath = project_dir + "/results/" + fileName

    print(savePath)

    pass


if __name__ == "__main__":

    # vars = setup()
    # print(f"Mesh size:  {vars.Nx}")
    save_data("test")

    pass