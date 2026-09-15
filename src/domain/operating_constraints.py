from dataclasses import dataclass


@dataclass(frozen=True)
class OperatingConstraints:
    """
    Restrições operacionais da planta.

    Utilizadas pelo MPC, validação do Twin e monitoramento.
    """

    level_min: float
    level_max: float

    pressure_min: float
    pressure_max: float

    feedwater_min: float
    feedwater_max: float