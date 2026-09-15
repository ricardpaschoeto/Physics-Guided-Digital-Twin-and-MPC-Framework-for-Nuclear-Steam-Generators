from dataclasses import dataclass

@dataclass(frozen=True)
class ControlAction:

    feedwater_flow_setpoint: float