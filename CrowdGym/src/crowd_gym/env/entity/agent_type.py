from dataclasses import dataclass

@dataclass
class AgentType:
    """
    A schema to create the agent objects.
    If sampling using uniform distribution, it is intended that the values are referred to as [min, max].
    If sample using gaussian distribution, it is intended that the values are referred to as [mean, std].
    """    
    speed: tuple[float, float]  = (0.8, 0.8)
    tau: tuple[float, float] = (0.5, 0.5)
    mass: tuple[float, float] = (80, 80)               
    radius_side: tuple[float, float] = (0.3, 0.3)
    radius_front: tuple[float, float] = (0.3, 0.3)