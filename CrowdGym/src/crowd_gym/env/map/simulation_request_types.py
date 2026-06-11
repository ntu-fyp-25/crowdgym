from dataclasses import dataclass
from enum import Enum


class SimulationRequestType(Enum):
    CALCULATE = 0
    UPDATE = 1

@dataclass
class SimulationRequest:
    request_type: SimulationRequestType
    agent_id_list: list[int]
    exit_ids: list[int]

