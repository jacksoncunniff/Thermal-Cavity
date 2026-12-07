import math
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from src.solver.mesh import Mesh

class Plotter:

    def __init__(
        self,
        outputDir: str,
        mesh: Mesh

    ):
        
        self.outputdir = outputDir
        self.mesh = mesh

    def plot2DScalar(self, field: np.ndarray):

        x_edges = np.arange(self.mesh.Nx + 1) * mesh.dx
        z_edges = np.arange(self.mesh.Nz + 1) * mesh.dz

        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")

        image = ax.pcolormesh(
            x_edges,
            z_edges,
            field,
            shading="flat",
            # cmap="inferno",
        )

        ax.set(
            xlabel="x [μm]",
            ylabel="Depth [μm]",
            title="field",
        )
        ax.set_aspect("equal")
        ax.invert_yaxis()

        fig.colorbar(image, ax=ax, label="Field")

        return fig, ax
        

    def plot2DVector(self, u: np.ndarray, v: np.ndarray, xlab: str, ylab: str, title: str):

        nx, ny = self.mesh.Nx, self.mesh.Ny  # physical cell counts
        dx, dy = self.mesh.dx, self.mesh.dy

        u = u.reshape(ny + 2, nx + 2)[1:-1, 1:-1].copy()
        v = v.reshape(ny + 2, nx + 2)[1:-1, 1:-1].copy()

        x_edges = np.arange(nx + 1) * dx
        y_edges = np.arange(ny + 1) * dy
        x_centers = (np.arange(nx) + 0.5) * dx
        y_centers = (np.arange(ny) + 0.5) * dy
        X, Y = np.meshgrid(x_centers, y_centers)

        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        ax.set_xlim(x_edges[0], x_edges[-1])
        ax.set_ylim(y_edges[-1], y_edges[0])  # y=0 at the top

        X, Y = np.meshgrid(self.mesh.x, self.mesh.y)

        u = np.where(np.abs(u) > 1e-4, u, 0)
        v = np.where(np.abs(v) > 1e-4, v, 0)
        speed = np.hypot(u, v)

        stride=1
        selection = (slice(None, None, stride),
                    slice(None, None, stride))

        arrows = ax.quiver(
            X[selection],
            Y[selection],
            u[selection],
            v[selection],
            speed[selection],
            angles="xy",
            scale_units="width",
            scale= 7 * max(float(speed.max()), 1e-12),
            cmap="viridis", 
        )

        ax.set(
            xlabel=xlab,
            ylabel=ylab,
            title=title,
        )
        ax.set_aspect("equal")
        fig.colorbar(arrows, ax=ax, label="Speed [m/s]")

        return fig, ax


    def plot1DScalar(self,):

        pass

