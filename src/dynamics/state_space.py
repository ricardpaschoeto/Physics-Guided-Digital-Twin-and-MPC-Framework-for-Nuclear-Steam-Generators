from abc import ABC, abstractmethod
import numpy as np
from dataclasses import dataclass
from typing import Callable, Optional, Union


class StateSpaceModel:
    """
    Represents a continuous or discrete-time state-space model.
    
    For linear systems:
        dx/dt = A*x + B*u  (continuous)
        y = C*x + D*u
    
    For nonlinear systems:
        dx/dt = f(x, u)
        y = h(x, u)
    """

    def __init__(
        self,
        A: Optional[np.ndarray] = None,
        B: Optional[np.ndarray] = None,
        C: Optional[np.ndarray] = None,
        D: Optional[np.ndarray] = None,
        f: Optional[Callable] = None,
        h: Optional[Callable] = None,
        dt: Optional[float] = None,
        is_nonlinear: bool = False
    ):
        """
        Initialize the state-space model.
        
        Parameters
        ----------
        A : np.ndarray
            State matrix (n x n)
        B : np.ndarray
            Input matrix (n x m)
        C : np.ndarray
            Output matrix (p x n)
        D : np.ndarray
            Feedthrough matrix (p x m)
        f : Callable
            Nonlinear state equation: f(x, u) -> dx/dt
        h : Callable
            Nonlinear output equation: h(x, u) -> y
        dt : float
            Sample time (for discrete-time models)
        is_nonlinear : bool
            Whether model is nonlinear
        """
        self.A = A
        self.B = B
        self.C = C
        self.D = D
        self.f = f
        self.h = h
        self.dt = dt
        self.is_nonlinear = is_nonlinear

    def state_equation(
        self,
        x: np.ndarray,
        u: np.ndarray
    ) -> np.ndarray:
        """
        Compute state derivative dx/dt or state update x(k+1).
        
        Parameters
        ----------
        x : np.ndarray
            State vector (n,)
        u : np.ndarray
            Input vector (m,)
            
        Returns
        -------
        np.ndarray
            State derivative (continuous) or next state (discrete)
        """
        if self.is_nonlinear and self.f is not None:
            return self.f(x, u)
        
        if self.A is None or self.B is None:
            raise ValueError("Linear state equation requires A and B matrices")
        
        # Linear state equation: dx/dt = A*x + B*u
        return self.A @ x + self.B @ u

    def output_equation(
        self,
        x: np.ndarray,
        u: np.ndarray
    ) -> np.ndarray:
        """
        Compute output y = C*x + D*u.
        
        Parameters
        ----------
        x : np.ndarray
            State vector (n,)
        u : np.ndarray
            Input vector (m,)
            
        Returns
        -------
        np.ndarray
            Output vector (p,)
        """
        if self.is_nonlinear and self.h is not None:
            return self.h(x, u)
        
        if self.C is None:
            raise ValueError("Output equation requires C matrix")
        
        # Default to identity if C not specified
        y = self.C @ x
        
        if self.D is not None:
            y += self.D @ u
        
        return y

    def predict(
        self,
        x: np.ndarray,
        u: np.ndarray,
        method: str = "euler"
    ) -> np.ndarray:
        """
        Predict next state using numerical integration (continuous) 
        or discrete update.
        
        Parameters
        ----------
        x : np.ndarray
            Current state
        u : np.ndarray
            Input signal
        method : str
            Integration method: "euler", "rk4"
            
        Returns
        -------
        np.ndarray
            Next state x(t+dt)
        """
        if self.dt is None:
            raise ValueError("Sample time dt must be specified for prediction")
        
        if method == "euler":
            dx = self.state_equation(x, u)
            return x + self.dt * dx
        
        elif method == "rk4":
            # 4th-order Runge-Kutta integration
            k1 = self.state_equation(x, u)
            k2 = self.state_equation(x + 0.5 * self.dt * k1, u)
            k3 = self.state_equation(x + 0.5 * self.dt * k2, u)
            k4 = self.state_equation(x + self.dt * k3, u)
            
            return x + (self.dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        
        else:
            raise ValueError(f"Unknown integration method: {method}")

    def simulate(
        self,
        x0: np.ndarray,
        U: np.ndarray,
        method: str = "rk4"
    ) -> tuple:
        """
        Simulate system trajectory.
        
        Parameters
        ----------
        x0 : np.ndarray
            Initial state
        U : np.ndarray
            Input sequence (N_steps x m)
        method : str
            Integration method
            
        Returns
        -------
        tuple
            (X, Y) - State and output trajectories
        """
        N = U.shape[0]
        n = x0.shape[0]
        p = self.C.shape[0] if self.C is not None else n
        
        X = np.zeros((N + 1, n))
        Y = np.zeros((N, p))
        
        X[0] = x0
        
        for k in range(N):
            u_k = U[k]
            X[k + 1] = self.predict(X[k], u_k, method=method)
            Y[k] = self.output_equation(X[k + 1], u_k)
        
        return X, Y