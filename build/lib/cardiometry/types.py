from typing import NamedTuple
from typing_extensions import Self
from enum import Enum


class UnitFloat(float):
    def __new__(cls: type[Self], value: float, *args, **kwargs) -> Self:
        return super().__new__(cls, value)

    def __init__(self, value: float, unit: str, **kwargs) -> None:
        self.value = float(value)  # don't nest UnitFloats
        self.unit = unit
        self.__dict__ |= kwargs

    def __str__(self) -> str:
        return f'{self:.2f} {self.unit}'

    def __truediv__(self, value: float) -> float:
        if isinstance(value, UnitFloat):
            unit = f'{self.unit}/{value.unit}'
            return UnitFloat(super().__truediv__(value), unit)
        return super().__truediv__(value)

    @property
    def is_nan(self) -> bool:
        return self.value != self.value


class UnitMeanStd(UnitFloat):
    def __init__(self, value: float, std: float, unit: str, **kwargs) -> None:
        super().__init__(value, unit, **kwargs)
        self.std = std

    def __str__(self) -> str:
        return f'{self:.2f} ± {self.std:.2f} {self.unit}'


class Scar(UnitFloat):
    def __init__(self, value: float, threshold: int, unit: str = '%', **kwargs) -> None:
        super().__init__(value, unit, **kwargs)
        self.threshold = threshold


class ScarVolume:
    def __init__(self, percentage: float, volume: float) -> None:
        self.percentage = UnitFloat(percentage, '%')
        self.volume = UnitFloat(volume, 'ml')

    def __str__(self) -> str:
        return f'{self.percentage} ({self.volume})'

    def __repr__(self) -> str:
        return repr(self.__dict__)


class Size(NamedTuple):
    x: int | float
    y: int | float


class Modality(Enum):
    T1 = 'T1'
    T1_POST = 'T1_POST'
    T2 = 'T2'
    ECV = 'ECV'