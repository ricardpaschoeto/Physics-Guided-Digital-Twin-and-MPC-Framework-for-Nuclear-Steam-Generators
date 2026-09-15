from dataclasses import dataclass

from domain.state import SteamGeneratorState
from domain.operating_constraints import (
    OperatingConstraints
)
from domain.steam_generator_kpis import (
    SteamGeneratorKPIs
)


@dataclass(frozen=True)
class SteamGeneratorConfig:

    name: str

    nominal_level: float

    nominal_pressure: float

    sample_time: float


class SteamGenerator:

    def __init__(
        self,
        config: SteamGeneratorConfig,
        constraints: OperatingConstraints
    ):

        self.config = config
        self.constraints = constraints

    def is_safe_state(
        self,
        state: SteamGeneratorState
    ) -> bool:

        return all(

            [

                self.constraints.level_min
                <= state.level
                <= self.constraints.level_max,

                self.constraints.pressure_min
                <= state.pressure
                <= self.constraints.pressure_max,

                self.constraints.feedwater_min
                <= state.feedwater_flow
                <= self.constraints.feedwater_max

            ]

        )

    def calculate_kpis(
        self,
        current: SteamGeneratorState,
        previous: SteamGeneratorState
    ) -> SteamGeneratorKPIs:

        level_span = (
            self.constraints.level_max -
            self.constraints.level_min
        )

        inventory_index = (
            current.level -
            self.constraints.level_min
        ) / level_span

        shrink_swell_index = (

            -0.7 *
            (
                current.pressure -
                previous.pressure
            )

            +

            0.3 *
            (
                current.steam_flow -
                previous.steam_flow
            )

        )

        pressure_margin = (
            self.constraints.pressure_max -
            current.pressure
        )

        level_margin = min(

            current.level -
            self.constraints.level_min,

            self.constraints.level_max -
            current.level

        )

        return SteamGeneratorKPIs(

            inventory_index=inventory_index,

            shrink_swell_index=shrink_swell_index,

            pressure_margin=pressure_margin,

            level_margin=level_margin

        )