from dataclasses import dataclass


@dataclass(frozen=True)
class SteamGeneratorKPIs:
    """
    Indicadores operacionais calculados
    a partir do estado atual do Gerador de Vapor.
    """

    inventory_index: float

    shrink_swell_index: float

    pressure_margin: float

    level_margin: float