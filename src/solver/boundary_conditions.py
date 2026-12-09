from dataclasses import dataclass, field
"""
This file specifies the data types for the boundary conditions for the thermal cavity.

Generally, the walls will be specified with no slip conditions and a fixed temperature or gradient.

When dataclass has frozen=True, the object cannot be modified after creation
"""

@dataclass(frozen=True)
class GenericBoundaryCondition:
    # generic robin condition
    # g = a*u + b * du/dn
    a: float
    b: float

@dataclass(frozen=True)
class FixedTemperature(GenericBoundaryCondition):
    value: float

@dataclass(frozen=True)
class FixedHeatFlux:
    value: float

@dataclass(frozen=True)
class Adiabatic:
    pass

ThermalCondition = FixedTemperature | Adiabatic | FixedHeatFlux

@dataclass(frozen=True)
class NoSlipWall:
    velocity: tuple[float, float]
    thermal: ThermalCondition

@dataclass(frozen=True)
class MovingLid:
    lidSpeed: float
    thermal: ThermalCondition

@dataclass(frozen=True)
class CavityBoundaries:
    
    top: MovingLid

    left: NoSlipWall
    bottom: NoSlipWall
    right: NoSlipWall

