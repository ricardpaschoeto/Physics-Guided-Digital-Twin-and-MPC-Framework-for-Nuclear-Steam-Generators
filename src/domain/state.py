from dataclasses import dataclass
from datetime import datetime

@dataclass(frozen=True)
class SteamGeneratorState:

    timestamp: datetime

    level: float

    pressure: float

    steam_flow: float

    feedwater_flow: float

    reactor_power: float