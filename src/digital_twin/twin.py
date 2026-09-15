import numpy as np
from typing import Optional, Tuple, Dict, Any
from abc import ABC, abstractmethod
from datetime import datetime


class StateEstimator(ABC):
    """
    Abstract base class for state estimators (Kalman, EKF, UKF).
    Defines the interface that all estimators must implement.
    """

    @abstractmethod
    def initialize(
        self,
        x0: np.ndarray,
        P0: np.ndarray
    ) -> None:
        """Initialize state estimate and covariance."""
        pass

    @abstractmethod
    def update(
        self,
        y: np.ndarray,
        u: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Update state estimate with measurement.
        Returns estimated state.
        """
        pass

    @abstractmethod
    def predict(
        self,
        u: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Predict next state."""
        pass

    @abstractmethod
    def get_state_estimate(self) -> np.ndarray:
        """Get current state estimate."""
        pass

    @abstractmethod
    def get_covariance(self) -> np.ndarray:
        """Get state estimation error covariance."""
        pass


class DigitalTwin:
    """
    Digital Twin for Nuclear Steam Generator.
    
    Combines:
    - Dynamic system model (state-space)
    - State estimator (Kalman, EKF, or UKF) via Dependency Injection
    - Predictor for forecasting
    
    Responsibilities:
    - State estimation from noisy measurements
    - System prediction
    - Monitoring and anomaly detection
    - Scenario analysis
    
    Key Feature: Estimator can be swapped easily via Dependency Injection.
    """

    def __init__(
        self,
        model: Any,
        estimator: StateEstimator,
        predictor: Any,
        process_noise: Optional[np.ndarray] = None,
        measurement_noise: Optional[np.ndarray] = None
    ):
        """
        Initialize Digital Twin with Dependency Injection.
        
        Parameters
        ----------
        model : DynamicModel
            System dynamics model (e.g., state-space model from identification)
        estimator : StateEstimator
            State estimator implementing the StateEstimator interface
            (e.g., KalmanEstimator, ExtendedKalmanEstimator, UnscentedKalmanEstimator)
        predictor : Predictor
            Predictor for forecasting system outputs
        process_noise : np.ndarray, optional
            Process noise covariance matrix Q
        measurement_noise : np.ndarray, optional
            Measurement noise covariance matrix R
        """
        self.model = model
        self.estimator = estimator
        self.predictor = predictor
        
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        
        # State tracking
        self.x_estimate = None
        self.covariance = None
        self.history = {
            "timestamps": [],
            "states": [],
            "measurements": [],
            "inputs": [],
            "predictions": []
        }

    def set_estimator(
        self,
        estimator: StateEstimator
    ) -> None:
        """
        Change estimator at runtime (Dependency Injection).
        Allows easy switching between Kalman, EKF, and UKF.
        
        Parameters
        ----------
        estimator : StateEstimator
            New estimator instance
        """
        self.estimator = estimator
        print(f"Estimator changed to {estimator.__class__.__name__}")

    def initialize(
        self,
        x0: np.ndarray,
        P0: Optional[np.ndarray] = None
    ) -> None:
        """
        Initialize Digital Twin state estimate.
        
        Parameters
        ----------
        x0 : np.ndarray
            Initial state estimate
        P0 : np.ndarray, optional
            Initial error covariance
        """
        self.x_estimate = x0
        
        if P0 is None:
            # Default: high uncertainty
            n = x0.shape[0]
            P0 = np.eye(n) * 1.0
        
        self.covariance = P0
        
        # Initialize estimator
        self.estimator.initialize(x0, P0)
        
        # Reset history
        self.history = {
            "timestamps": [datetime.now()],
            "states": [x0.copy()],
            "measurements": [],
            "inputs": [],
            "predictions": []
        }

    def step(
        self,
        y_measured: np.ndarray,
        u_control: Optional[np.ndarray] = None,
        timestamp: Optional[datetime] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Single timestep: measure, estimate, and predict.
        
        Parameters
        ----------
        y_measured : np.ndarray
            Measured output (p,)
        u_control : np.ndarray, optional
            Control input (m,)
        timestamp : datetime, optional
            Measurement timestamp
            
        Returns
        -------
        tuple
            (x_estimated, y_predicted) - Estimated state and predicted output
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        # Step 1: Prediction (model-based)
        x_prior = self.estimator.predict(u_control)
        
        # Step 2: Measurement update (data-driven)
        x_posterior = self.estimator.update(y_measured, u_control)
        
        # Step 3: Get current estimates
        self.x_estimate = self.estimator.get_state_estimate()
        self.covariance = self.estimator.get_covariance()
        
        # Step 4: Predict output
        y_predicted = self.model.output_equation(self.x_estimate, u_control)
        
        # Step 5: Log history
        self.history["timestamps"].append(timestamp)
        self.history["states"].append(self.x_estimate.copy())
        self.history["measurements"].append(y_measured.copy())
        
        if u_control is not None:
            self.history["inputs"].append(u_control.copy())
        
        self.history["predictions"].append(y_predicted.copy())
        
        return self.x_estimate, y_predicted

    def predict_ahead(
        self,
        n_steps: int,
        u_sequence: Optional[np.ndarray] = None,
        method: str = "rk4"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict system trajectory several steps ahead.
        
        Parameters
        ----------
        n_steps : int
            Number of steps to predict
        u_sequence : np.ndarray, optional
            Input sequence (n_steps x m)
        method : str
            Integration method ("euler" or "rk4")
            
        Returns
        -------
        tuple
            (X_pred, Y_pred) - Predicted state and output trajectories
        """
        x0 = self.x_estimate
        
        if u_sequence is None:
            # Use zero input if not provided
            m = 1  # Assume single input
            u_sequence = np.zeros((n_steps, m))
        
        # Use model to simulate
        X_pred, Y_pred = self.model.simulate(x0, u_sequence, method=method)
        
        return X_pred, Y_pred

    def detect_anomaly(
        self,
        y_measured: np.ndarray,
        y_predicted: np.ndarray,
        threshold: float = 2.0
    ) -> bool:
        """
        Detect anomalies by comparing measurement vs prediction.
        
        Parameters
        ----------
        y_measured : np.ndarray
            Measured output
        y_predicted : np.ndarray
            Model-predicted output
        threshold : float
            Anomaly threshold (in standard deviations)
            
        Returns
        -------
        bool
            True if anomaly detected
        """
        residual = np.linalg.norm(y_measured - y_predicted)
        
        # Use measurement noise as reference
        if self.measurement_noise is not None:
            noise_level = np.sqrt(np.trace(self.measurement_noise))
        else:
            noise_level = 1.0
        
        is_anomaly = residual > threshold * noise_level
        
        return is_anomaly

    def get_diagnostics(self) -> Dict[str, Any]:
        """
        Get current diagnostics and health indicators.
        
        Returns
        -------
        dict
            Diagnostics including state, covariance, residuals
        """
        latest_measurement = (
            self.history["measurements"][-1] 
            if self.history["measurements"] 
            else None
        )
        
        latest_prediction = (
            self.history["predictions"][-1] 
            if self.history["predictions"] 
            else None
        )
        
        residual = None
        if latest_measurement is not None and latest_prediction is not None:
            residual = latest_measurement - latest_prediction
        
        return {
            "timestamp": self.history["timestamps"][-1] if self.history["timestamps"] else None,
            "state_estimate": self.x_estimate,
            "state_covariance": self.covariance,
            "latest_measurement": latest_measurement,
            "latest_prediction": latest_prediction,
            "residual": residual,
            "estimator_type": self.estimator.__class__.__name__,
            "history_length": len(self.history["timestamps"])
        }

    def get_history(self) -> Dict[str, list]:
        """Get full history of states, measurements, and predictions."""
        return self.history

    def reset_history(self) -> None:
        """Clear history (useful for new experiments)."""
        self.history = {
            "timestamps": [],
            "states": [],
            "measurements": [],
            "inputs": [],
            "predictions": []
        }