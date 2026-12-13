# SteamGen-AI



> An Open-Source Framework for Data-Driven Modeling, Digital Twins, State Estimation, and Advanced Control of Nuclear Steam Generators



---



## Overview



SteamGen-AI is an open-source research and engineering framework designed to bridge the gap between classical process control, modern system identification, Digital Twins, and Machine Learning for Nuclear Steam Generators (SGs).



The project combines:



- Data-Driven System Identification

- Digital Twin Technology

- Sparse Identification of Nonlinear Dynamics (PySINDy)

- Model Predictive Control (MPC)

- Adaptive MPC

- Kalman Filtering

- Fault Detection \& Diagnostics

- Industrial Data Analytics

- Physics-Guided Modeling



The primary goal is to create a reusable research-grade framework capable of learning the dynamics of Nuclear Steam Generators directly from plant data and deploying those models in advanced monitoring, forecasting, optimization, and control applications.




## What this project demonstrates

SteamGen-AI is a working example of a **data-driven project for a sensor-rich, safety-critical industrial system**. It shows how plant data, physics, system identification, state estimation, and advanced control can be combined into one engineering workflow:

- Learning dynamic models from operational data with SINDy, Koopman, and N4SID
- Estimating unmeasured states with Kalman, Extended Kalman, and Unscented Kalman filters
- Designing and validating PID, LQR, MPC, and adaptive MPC strategies
- Diagnosing faults such as sensor bias, steam leaks, stuck valves, and feedwater pump failures
- Validating models through historical replay, multi-step prediction, and controller benchmarks

**Relevant for:** industrial operations that need predictive maintenance, anomaly detection, digital twins, or advanced control, with validation and safety treated as first-class requirements.

**Status:** research and engineering framework under active development. See the disclaimer at the end of this README before any safety-critical use.

**Author:** Ricardo Luiz Moreira Paschoeto, Electronic and Computer Engineer working on data-driven AI/ML projects for industry. [Connect on LinkedIn](https://www.linkedin.com/in/ricardo-paschoeto-719a9824/)

---

# Motivation



Steam Generator water level control remains one of the most challenging problems in Pressurized Water Reactors (PWRs).



Key challenges include:



- Strong nonlinear behavior

- Shrink-Swell phenomenon

- Non-minimum phase dynamics

- Mechanical oscillations

- Parameter variation with operating power

- Measurement uncertainty

- Actuator constraints

- Feedwater flow limitations



Traditional approaches rely on:



- PID

- Gain Scheduling

- IMC

- LQG

- MPC



This project extends those classical methods using modern system identification and Digital Twin methodologies.



---



# Vision



SteamGen-AI aims to become a platform where researchers and engineers can:



- Build Digital Twins from real plant data

- Discover governing equations using Sparse Identification

- Compare SINDy, Koopman, and N4SID models

- Design advanced MPC and Adaptive MPC controllers

- Develop state estimators

- Evaluate fault scenarios

- Benchmark identification and control strategies

- Publish reproducible research



---



# Architecture



```text

Raw Data

   ↓

Data Quality Layer

   ↓

System Identification

(SINDy / Koopman / N4SID)

   ↓

State-Space Model

   ↓

Digital Twin

  ↓

State Estimator

(Kalman / EKF / UKF)

   ↓

Predictor

   ↓

MPC / Adaptive MPC

   ↓

Steam Generator

```



---



# Main Features



## Data Quality Layer



Industrial data is rarely clean.



SteamGen-AI includes:



- Missing value handling

- Outlier detection

- Signal reconstruction

- Instrument saturation detection

- Hampel filtering

- Savitzky-Golay filtering

- Sensor validation



### Objectives



- Improve signal quality

- Preserve process dynamics

- Enable reliable derivative estimation

- Increase system identification accuracy



---



## System Identification



The framework supports multiple identification techniques.



### SINDy



Sparse Identification of Nonlinear Dynamics.



Capabilities:



- Automatic discovery of dynamic equations

- Interpretable models

- Sparse representations

- Physics-guided feature selection



Example output:



```math

dL/dt =

0.82 F_w

-0.47 F_s

+0.03 P

```



---



### Koopman Operator Models



Suitable for:



- Nonlinear systems

- Dynamic mode decomposition

- Linear embeddings



---



### N4SID



Subspace Identification.



Suitable for:



- State-space discovery

- Control-oriented models

- Industrial process identification



---



# Digital Twin



The Digital Twin is the central component of the framework.



Responsibilities:



- State estimation

- Prediction

- Monitoring

- Scenario analysis

- Controller validation



Capabilities:



```text

Real Plant

      │
      ▼
Measurements

      │
      ▼

Digital Twin

      │
      ▼
Predicted States

      │
      ▼

Optimization / Control

```



---



# State Estimation



Industrial measurements contain:



- Noise

- Delays

- Missing values

- Sensor uncertainty



SteamGen-AI supports:



## Kalman Filter



For linear systems.



```python

KalmanEstimator

```



---



## Extended Kalman Filter



For nonlinear systems.



```python

ExtendedKalmanEstimator

```



---



## Unscented Kalman Filter



For highly nonlinear systems.



```python

UnscentedKalmanEstimator

```



---



# Predictive Control



## PID



Baseline controller.



```python

PIDController

```



---



## LQR



Optimal state feedback.



```python

LQRController

```



---



## Model Predictive Control



Optimization-based control.



Features:



- Input constraints

- Output constraints

- Move suppression

- Soft and hard limits



```python

MPCController

```



---



## Adaptive MPC



The flagship controller of the project.



Workflow:



```text

New Data

     ↓

Re-identification

     ↓

Updated Model

     ↓

Updated Twin

     ↓

Updated MPC

```



```python

AdaptiveMPCController

```



---



# Shrink-Swell Modeling



One of the core objectives of the project.



The framework explicitly addresses:



```text

Steam Flow Increase

     ↓

Pressure Reduction

     ↓

Bubble Expansion

     ↓

Apparent Level Rise

```



and



```text

Feedwater Increase

     ↓

Bubble Collapse

     ↓

Apparent Level Drop

```



Possible approaches include:



- SINDy-based discovery

- Pressure-state inclusion

- Delay embedding

- Physics-informed constraints

- Latent state estimation



---



# Fault Diagnostics



The framework supports fault simulation and detection.



## Fault Types



### Feedwater Pump Failure



```python

FeedwaterFault

```



---



### Sensor Bias



```python

SensorFault

```



---



### Steam Leak



```python

SteamLeakFault

```



---



### Valve Stuck



```python

ValveFault

```



---



# Forecasting



SteamGen-AI can generate forecasts for:



## Water Level



```python

LevelForecaster

```



---



## Pressure



```python

PressureForecaster

```



---



# Experimental Notebooks



## EDA



### 01\_sensor\_quality.ipynb



Sensor validation and data quality assessment.



---



### 02\_operating\_regimes.ipynb



Identification of operating modes.



---



### 03\_correlation\_analysis.ipynb



Correlation and causal analysis.



---



### 04\_delay\_analysis.ipynb



Dead-time estimation.



---



### 05\_phase\_space\_analysis.ipynb



Dynamic phase portrait analysis.



---



### 06\_sindy\_feature\_selection.ipynb



Feature library evaluation for SINDy.



---



### 07\_digital\_twin\_validation.ipynb



Digital Twin performance validation.



---



# Validation Strategy



A Digital Twin is only useful if it reproduces plant behavior.



Validation levels include:



## Historical Replay



```text

Real Inputs

     ↓

Digital Twin

     ↓

Predicted Outputs

```



Metrics:



- RMSE

- MAE

- R²

- NRMSE



---



## Multi-Step Prediction



Prediction horizons:



- 1 minute

- 5 minutes

- 15 minutes

- 60 minutes



---



## Controller Validation



Comparison of:



```text

Historical Operation

vs

MPC

vs

Adaptive MPC

```



---



# Benchmark Framework



SteamGen-AI provides reproducible benchmarks.



Examples:



```text

PID vs MPC



MPC vs Adaptive MPC



SINDy vs Koopman



SINDy vs N4SID

```



Metrics:



- RMSE

- MAE

- IAE

- ISE

- Overshoot

- Settling Time

- Constraint Violations



---



# Project Structure



```text

steamgen-ai



├── src/

│   └── steamgen\_ai/

│

│       ├── domain/

│       ├── services/

│       ├── repositories/

│

│       ├── datasets/

│       ├── identification/

│       ├── dynamics/

│       ├── digital\_twin/

│       ├── controllers/

│       ├── estimators/

│       ├── faults/

│       ├── forecasting/

│       ├── diagnostics/

│       ├── visualization/

│       └── utils/

│

├── eda/

├── notebooks/

├── experiments/

├── benchmarks/

├── tests/

├── papers/

├── docs/

└── examples/

```



---



# Design Principles



The project follows:



- Domain Driven Design (DDD)

- SOLID Principles

- Clean Architecture

- Strategy Pattern

- Factory Pattern

- Repository Pattern

- Dependency Injection

- Interface Segregation



---



# Long-Term Roadmap



## Phase 1



- Data Processing

- SINDy Integration

- Basic MPC



---



## Phase 2



- Digital Twin

- Kalman State Estimation



---



## Phase 3



- Adaptive MPC

- Online Re-Identification



---



## Phase 4



- Fault Detection

- Predictive Maintenance



---



## Phase 5



- Koopman Models

- PINNs

- Neural ODEs



---



## Phase 6



- Full Self-Updating Digital Twin



---



# Research Topics



Potential publications:



- Data-Driven Modeling of Nuclear Steam Generators Using SINDy

- Adaptive MPC Based on Online Sparse Identification

- Digital Twins for Nuclear Steam Generator Monitoring

- Benchmarking SINDy, Koopman and N4SID for Industrial Dynamics

- Kalman-Aided Sparse System Identification

- Physics-Informed Sparse Discovery of Steam Generator Dynamics



---



# Disclaimer



This project is intended for research, education, and engineering studies.



It is not intended for deployment in safety-critical Nuclear I\&C systems without appropriate verification, validation, qualification, and regulatory approval.



---



# Author



Ricardo Luiz Moreira Paschoeto



SteamGen-AI Project



Machine Learning • Digital Twins • Advanced Control • System Identification • 