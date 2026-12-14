import math
import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import List
from src.solver.mesh import Mesh

class Plotter:

    def __init__(
        self,
        outputDir: str,
        mesh: Mesh | None

    ):
        
        self.outputdir = outputDir
        self.mesh = mesh

    def plot2DScalar(
        self,
        field,
        x_edges=None,
        z_edges=None,
        xlab: str = "x [μm]",
        ylab: str = "Depth [μm]",
        title: str = "",
        *,
        cmap: str = "viridis",
        field_label: str = "Field",
        vmin: float | None = None,
        vmax: float | None = None,
    ):
        if (x_edges is None) != (z_edges is None):
            raise ValueError("Provide both x_edges and z_edges.")

        if isinstance(field, Mapping):
            datasets = list(field.items())
        else:
            values = np.asarray(field)
            if values.ndim == 2:
                datasets = [(field_label, values)]
            elif values.ndim == 3:
                datasets = [
                    (f"Dataset {i}", values_2d)
                    for i, values_2d in enumerate(values, start=1)
                ]
            else:
                raise ValueError("Provide a 2D field or a 3D stack of 2D fields.")

        if not datasets:
            raise ValueError("Provide at least one field.")

        panels = []
        for label, data in datasets:
            if isinstance(data, tuple) and len(data) == 3:
                xs, zs, values = data
            else:
                if x_edges is None:
                    if self.mesh is None:
                        raise ValueError("Provide grid edges or set self.mesh.")
                    x_edges = np.arange(self.mesh.Nx + 1) * self.mesh.dx
                    z_edges = np.arange(self.mesh.Nz + 1) * self.mesh.dz
                xs, zs, values = x_edges, z_edges, data

            xs, zs, values = map(np.asarray, (xs, zs, values))
            if xs.ndim != 1 or zs.ndim != 1 or min(xs.size, zs.size) < 2:
                raise ValueError(f"{label!r} needs 1D x and z edge arrays.")

            expected = (zs.size - 1, xs.size - 1)
            if values.shape != expected:
                raise ValueError(
                    f"{label!r} has shape {values.shape}; expected {expected} "
                    "from its edge arrays."
                )

            panels.append((label, xs, zs, values))

        ncols = min(3, len(panels))
        nrows = (len(panels) + ncols - 1) // ncols
        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(6 * ncols, 5 * nrows),
            layout="constrained",
            squeeze=False,
        )

        for ax, (label, xs, zs, values) in zip(axes.flat, panels):
            image = ax.pcolormesh(
                xs, zs, values, shading="flat", cmap=cmap, vmin=vmin, vmax=vmax
            )
            ax.set(xlabel=xlab, ylabel=ylab)
            ax.set_title(title or label if len(panels) == 1 else label)
            ax.set_aspect("equal")
            ax.invert_yaxis()
            fig.colorbar(image, ax=ax, label=field_label)

        for ax in axes.ravel()[len(panels):]:
            fig.delaxes(ax)

        if len(panels) > 1 and title:
            fig.suptitle(title)

        active_axes = axes.ravel()[:len(panels)]
        return fig, active_axes[0] if len(panels) == 1 else active_axes
        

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

    def plot1DScalar(
        self,
        field,
        x=None,
        xlab: str = "",
        ylab: str = "",
        title: str = "",
        *,
        cmap: str = "tab10",
        dots: List[str] | None = None
    ):
        named = isinstance(field, Mapping)

        if x is None:
            if not named:
                raise ValueError("Provide x or a mapping of labels to (x, values) pairs.")
            datasets = [
                (label, x_values, y_values)
                for label, (x_values, y_values) in field.items()
            ]
        elif named:
            datasets = [(label, x, values) for label, values in field.items()]
        else:
            values = np.asarray(field)
            if values.ndim not in (1, 2):
                raise ValueError("Provide a 1D dataset or a 2D array with one dataset per row.")
            datasets = [
                (f"Dataset {i}", x, row)
                for i, row in enumerate(np.atleast_2d(values), start=1)
            ]

        if not datasets:
            raise ValueError("Provide at least one dataset.")

        curves = []
        for label, x_values, y_values in datasets:
            xs = np.asarray(x_values)
            ys = np.asarray(y_values)
            if xs.ndim != 1 or xs.size == 0 or ys.shape != xs.shape:
                raise ValueError(
                    f"{label!r} needs matching nonempty 1D arrays, "
                    f"got x shape {xs.shape} and y shape {ys.shape}."
                )
            curves.append((label, xs, ys))

        # fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        fig, ax = plt.subplots()
        palette = plt.get_cmap(cmap)
        colors = palette(np.arange(len(curves)) % palette.N)

        for (label, xs, ys), color in zip(curves, colors):
            if dots is not None and label in dots:
                ax.plot(xs, ys, label=label, color=color, marker=".", linestyle="None")
            else:
                ax.plot(xs, ys, label=label, color=color)

        ax.set(xlabel=xlab, ylabel=ylab, title=title)
        if named or len(curves) > 1:
            ax.legend()

        return fig, ax



    def plot2DContour(
        self,
        fields: np.ndarray | Mapping[str, np.ndarray],
        xlab: str,
        ylab: str,
        title: str,
        *,
        field_label: str = "Field value",
        levels: int = 20,
        cmap: str = "viridis",
    ):
        nx, ny = self.mesh.Nx, self.mesh.Ny  # physical cell counts
        dx, dy = self.mesh.dx, self.mesh.dy

        x = (np.arange(nx) + 0.5) * dx
        y = (np.arange(ny) + 0.5) * dy

        panels = fields if isinstance(fields, Mapping) else {field_label: fields}
        if not panels:
            raise ValueError("Provide at least one scalar field.")

        fig, axes = plt.subplots(
            1, len(panels),
            figsize=(6 * len(panels), 5),
            layout="constrained",
            squeeze=False,
        )
        axes = axes[0]

        for ax, (label, field) in zip(axes, panels.items()):
            values = np.asarray(field)

            if values.size == (ny + 2) * (nx + 2):
                values = values.reshape(ny + 2, nx + 2)[1:-1, 1:-1]
            elif values.size == ny * nx:
                values = values.reshape(ny, nx)
            else:
                raise ValueError(
                    f"{label!r} has {values.size} values. Expected "
                    f"{ny * nx} physical cells or {(ny + 2) * (nx + 2)} with ghosts."
                )

            contours = ax.contourf(x, y, values, levels=levels, cmap=cmap)
            ax.set(xlabel=xlab, ylabel=ylab, xlim=(0, nx * dx), ylim=(ny * dy, 0))
            ax.set_aspect("equal")
            fig.colorbar(contours, ax=ax, label=label)

        fig.suptitle(title)
        return fig, axes


class ValidationDataReader:
    
    def __init__(self):
        self.validation_path = self.project_root() / 'tests' / 'ghia-validation-data.csv'
        # self.data = np.loadtxt(self.validation_path, delimiter=",")

    # def read_centerline(
    #     self,
    #     path: str | Path,
    #     axis: str,
    #     reynolds: int,
    # ) -> tuple[np.ndarray, np.ndarray]:
    #     axis = axis.strip().lower()
    #     if axis not in ("x", "y"):
    #         raise ValueError("axis must be 'x' or 'y'.")

    #     with Path(path).open(encoding="utf-8-sig", newline="") as file:
    #         header = next(csv.reader(file))
    #         data = np.loadtxt(file, delimiter=",", ndmin=2)
    #         x_col = header.index("x")

    #         # Search only the requested block because both blocks repeat the Re labels.
    #         start, stop = (0, x_col) if axis == "y" else (x_col, len(header))
    #         coordinate_col = header.index(axis, start, stop)
    #         available_re = header[coordinate_col + 1:stop]

    #         try:
    #             value_col = header.index(str(reynolds), coordinate_col + 1, stop)
    #         except ValueError:
    #             available = ", ".join(available_re)
    #             raise ValueError(
    #                 f"Re={reynolds} is unavailable for axis {axis!r}. "
    #                 f"Available Reynolds numbers are {available}."
    #             ) from None

    #         data = np.loadtxt(
    #             file,
    #             delimiter=",",
    #             usecols=(coordinate_col, value_col),
    #             ndmin=2,    
    #         )

    #     return data[:, 0], data[:, 1]    

    def project_root(self) -> Path:
        for parent in Path(__file__).resolve().parents:
            if (parent / "requirements.txt").is_file() and (parent / "src" / "solver").is_dir():
                return parent

        raise FileNotFoundError(f"Could not locate the Thermal-Cavity root from {__file__}")

