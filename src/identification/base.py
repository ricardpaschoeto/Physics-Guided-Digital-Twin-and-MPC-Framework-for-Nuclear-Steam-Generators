from abc import ABC
from abc import abstractmethod

class DynamicModel(ABC):

    @abstractmethod
    def fit(
        self,
        X,
        U
    ):
        pass

    @abstractmethod
    def predict(
        self,
        x,
        u
    ):
        pass

    @abstractmethod
    def simulate(
        self,
        x0,
        U
    ):
        pass