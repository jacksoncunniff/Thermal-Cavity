from numpy.linalg import matrix_rank
from pathlib import Path
import numpy as np


def save_data(fileName: str):
    
    project_dir = str(Path(__file__).parent.parent.parent)
    savePath = project_dir + "/results/" + fileName

    print(savePath)

    pass

class RankValueError(Exception):
    pass


def check_rank(matrix: np.ndarray):
    cols = np.size(matrix, axis=1)
    rank = matrix_rank(matrix)

    if cols != rank:
        raise RankValueError(f"Rank of matrix = {rank}\nNumber of cols = {cols}")