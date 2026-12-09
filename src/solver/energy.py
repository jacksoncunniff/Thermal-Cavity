import numpy as np

from numba import jit
from dataclasses import dataclass

"""
This file is to create the energy solve module that will feed into the overall solve loop.

The governing equation is outlined in ~/notebooks/thermal_module.ipynb

"""


class EnergyModule:

    def __init__():
        pass


    def getNusseltNumber() -> Tuple(float, float):
        """Function to calculate and return the local nusselt number along the cavity lid and bottom.
        The local nusselt number is calculated as the average of dT/dy over y=1 or y=0 over the [0,1]
        interval for the lid and bottom boundaries

        Args:
            None - reads current temperature state from parent class

        Returns:
            Tuple(float, float): returns the local nusselt numbers of the top and bottom walls 
             for the cavity in order: (Nu_top, Nu_bottom)
        """        

        return 0.0,  0.0

    pass