from dataclasses import dataclass

@dataclass
class Prediction:

    horizon: int

    states: list