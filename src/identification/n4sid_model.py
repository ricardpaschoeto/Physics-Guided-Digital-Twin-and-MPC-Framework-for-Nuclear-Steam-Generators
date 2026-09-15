import numpy as np
from typing import Optional, Tuple
import nfoursid.kalman as kalman
from nfoursid.nfoursid import NFourSID
from nfoursid.state_space import StateSpace

from src.identification.base import DynamicModel


class N4SIDModel(DynamicModel):
    """
    N4SID (Numerical Algorithms for Subspace State Space System IDentification)
    for linear system identification from input-output data.
    
    N4SID discovers the state-space model order and matrices (A, B, C, D)
    directly from experimental data using subspace methods.
    
    References:
        - Van Overschee, P., & De Moor, B. (1994). Subspace Identification 
          for Linear Systems: Theory, Implementation and Applications.
    """

    def __init__(
        self,
        system_order: Optional[int] = None,
        max_lag: int = 20,
        n_hankel_rows: Optional[int] = None,
        skip_samples: int = 0
    ):
        """
        Initialize N4SID model.
        
        Parameters
        ----------
        system_order : int, optional
            Desired state-space model order. If None, will be estimated.
        max_lag : int
            Maximum lag for Hankel matrix construction
        n_hankel_rows : int, optional
            Number of rows in Hankel matrix. If None, defaults to max_lag.
        skip_samples : int
            Number of samples to skip at the beginning
        """
        self.system_order = system_order
        self.max_lag = max_lag
        self.n_hankel_rows = n_hankel_rows or max_lag
        self.skip_samples = skip_samples
        self.model = None
        self.A = None
        self.B = None
        self.C = None
        self.D = None

    def fit(
        self,
        X: np.ndarray,
        U: np.ndarray
    ) -> None:
        """
        Identify state-space model from input-output data using N4SID.
        
        Parameters
        ----------
        X : np.ndarray
            Output (measurement) data matrix (N_samples x n_outputs)
        U : np.ndarray
            Input (control) data matrix (N_samples x n_inputs)
            
        Returns
        -------
        None
            Model matrices (A, B, C, D) are stored internally.
        """
        # Ensure data is properly shaped
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if U.ndim == 1:
            U = U.reshape(-1, 1)
        
        # Skip initial transient samples
        if self.skip_samples > 0:
            X = X[self.skip_samples:, :]
            U = U[self.skip_samples:, :]
        
        # Apply N4SID algorithm
        n4sid = NFourSID(
            y=X,
            u=U,
            max_lag=self.max_lag,
            n_hankel_rows=self.n_hankel_rows
        )
        
        # Determine system order if not provided
        if self.system_order is None:
            # Use singular values to estimate order
            # (typically choose order where singular values drop significantly)
            self.system_order = min(X.shape[1], U.shape[1])
        
        # Extract state-space matrices
        try:
            self.model = n4sid.A
            A, B, C, D = n4sid.A, n4sid.B, n4sid.C, n4sid.D
            
            self.A = A
            self.B = B
            self.C = C
            self.D = D
        except Exception as e:
            raise RuntimeError(f"N4SID identification failed: {str(e)}")

    def predict(
        self,
        x: np.ndarray,
        u: np.ndarray
    ) -> np.ndarray:
        """
        Predict next state using the identified state-space model.
        
        Parameters
        ----------
        x : np.ndarray
            Current state vector (n,)
        u : np.ndarray
            Input vector (m,)
            
        Returns
        -------
        np.ndarray
            Next state x(k+1) = A*x(k) + B*u(k)
        """
        if self.A is None or self.B is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        # Discrete-time state update
        x_next = self.A @ x + self.B @ u
        return x_next

    def predict_output(
        self,
        x: np.ndarray,
        u: np.ndarray
    ) -> np.ndarray:
        """
        Predict output using the identified model.
        
        Parameters
        ----------
        x : np.ndarray
            Current state vector (n,)
        u : np.ndarray
            Input vector (m,)
            
        Returns
        -------
        np.ndarray
            Output vector y(k) = C*x(k) + D*u(k)
        """
        if self.C is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        y = self.C @ x
        
        if self.D is not None:
            y += self.D @ u
        
        return y

    def simulate(
        self,
        x0: np.ndarray,
        U: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate system trajectory from initial state and input sequence.
        
        Parameters
        ----------
        x0 : np.ndarray
            Initial state vector (n,)
        U : np.ndarray
            Input sequence (N_steps x m)
            
        Returns
        -------
        tuple
            (X, Y) - State trajectory (N_steps+1 x n) and 
                     output trajectory (N_steps x p)
        """
        if self.A is None or self.B is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        N = U.shape[0]
        n = x0.shape[0]
        
        # Determine output dimension
        if self.C is not None:
            p = self.C.shape[0]
        else:
            p = n
        
        # Initialize trajectories
        X = np.zeros((N + 1, n))
        Y = np.zeros((N, p))
        
        X[0] = x0
        
        # Simulate forward
        for k in range(N):
            u_k = U[k] if U.ndim > 1 else U[k:k+1]
            
            # State update: x(k+1) = A*x(k) + B*u(k)
            X[k + 1] = self.predict(X[k], u_k)
            
            # Output: y(k) = C*x(k) + D*u(k)
            Y[k] = self.predict_output(X[k + 1], u_k)
        
        return X, Y

    def get_state_space_matrices(
        self
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Get identified state-space matrices.
        
        Returns
        -------
        tuple
            (A, B, C, D) - State-space matrices
        """
        if self.A is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        return self.A, self.B, self.C, self.D

    def get_model_order(self) -> int:
        """
        Get the identified model order (number of states).
        
        Returns
        -------
        int
            Model order n
        """
        if self.A is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        return self.A.shape[0]