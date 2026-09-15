import pysindy as ps
from src.identification.base import DynamicModel

class SINDyModel(
    DynamicModel
):
    def __init__(
        self,
        optimizer: ps.optimizers.Optimizer = ps.optimizers.STLSQ(threshold=0.1),
        feature_library: ps.feature_library.FeatureLibrary = ps.feature_library.PolynomialLibrary(degree=2),
        differentiation_method: ps.differentiation.DifferentiationMethod = ps.differentiation.FiniteDifference(),
    ):
        self.model = ps.SINDy(
            optimizer=optimizer,
            feature_library=feature_library,
            differentiation_method=differentiation_method
        )

    def fit(
        self,
        X,
        U
    ):
        self.model.fit(X, u=U)

    def predict(
        self,
        x,
        u
    ):
        return self.model.predict(x, u=u)

    def simulate(
        self,
        x0,
        U
    ):
        return self.model.simulate(x0, u=U)