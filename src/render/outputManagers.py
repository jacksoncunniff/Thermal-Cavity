import io
import os
import datetime as dt
import csv
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


class LogManager:
    def __init__(self, path, columns=None):
        self.path = Path(path)
        self.columns = columns
        self.path.parent.mkdir(parents=True, exist_ok=True)
        
        if columns is not None:
            self.configure_log(columns)

    def configure_log(self, columns):
        if self.columns is not None:
            raise RuntimeError("The diagnostics log is already configured.")

        columns = tuple(columns)
        with self.path.open("w", newline="") as file:
            csv.DictWriter(file, fieldnames=columns).writeheader()
        self.columns = columns


    def record(self, **values):
        with self.path.open("a", newline="") as file:
            csv.DictWriter(file, fieldnames=self.columns).writerow(values)

class IOManager:
    def __init__(self, directory: str):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def snapshot(self, step, time, **fields):
        path = self.directory / f"fields_{step:06d}.npz"
        np.savez_compressed(path, step=step, time=time, **fields)


    def final_fields(self, step, time, **fields):
        date = dt.datetime.today().strftime('%Y-%m-%d')
        i = 0
        path = self.directory / f"{date}_fields-final_{i}.npz"

        while path.exists():
            i += 1
            path = self.directory / f"{date}_fields-final_{i}.npz"

        np.savez_compressed(path, step=step, time=time, **fields)

    def run_statistics(self, *args):
        path = self.directory / f"{directory.name}"


