# 3D Newtonian Three-Body Problem Simulator

> **A pure Python numerical investigation of the classical gravitational three-body problem.**

A three-dimensional simulator of three mutually gravitating bodies under Newtonian mechanics, implemented using a custom vector framework, Velocity Verlet integration, adaptive timestep control, and conservation-based numerical diagnostics.

---

## Table of Contents

- [1. Introduction](#1-introduction)
- [2. Physical Model](#2-physical-model)
  - [2.1 Newton's Law of Universal Gravitation](#21-newtons-law-of-universal-gravitation)
  - [2.2 Equations of Motion](#22-equations-of-motion)
  - [2.3 Physical Assumptions](#23-physical-assumptions)
- [3. Numerical Integration: Velocity Verlet Method](#3-numerical-integration-velocity-verlet-method)
  - [3.1 Position Update](#31-position-update)
  - [3.2 Recalculation of Acceleration](#32-recalculation-of-acceleration)
  - [3.3 Velocity Update](#33-velocity-update)
  - [3.4 Why Velocity Verlet?](#34-why-velocity-verlet)
- [4. Adaptive Timestep Control](#4-adaptive-timestep-control)
  - [4.1 Step Comparison](#41-step-comparison)
  - [4.2 Error Estimation](#42-error-estimation)
  - [4.3 Adaptive Thresholds](#43-adaptive-thresholds)
- [5. Conservation Laws and Numerical Diagnostics](#5-conservation-laws-and-numerical-diagnostics)
  - [5.1 Total Mechanical Energy](#51-total-mechanical-energy)
  - [5.2 Linear Momentum](#52-linear-momentum)
  - [5.3 Angular Momentum](#53-angular-momentum)
  - [5.4 Centre of Mass](#54-centre-of-mass)
  - [5.5 Conservation-Based Step Acceptance](#55-conservation-based-step-acceptance)
- [6. Collision Detection](#6-collision-detection)
- [7. Numerical Failure Detection](#7-numerical-failure-detection)
- [8. Testing and Development](#8-testing-and-development)
- [9. Physical and Numerical Limitations](#9-physical-and-numerical-limitations)
- [10. Expected Numerical Errors and Termination Conditions](#10-expected-numerical-errors-and-termination-conditions)
- [11. Project Structure](#11-project-structure)
- [12. Requirements and Execution](#12-requirements-and-execution)
- [13. Project Scope](#13-project-scope)
- [Author](#author)

---

## 1. Introduction

The Newtonian three-body problem concerns the motion of three bodies interacting through their mutual gravitational attraction.

For two isolated bodies, the equations of motion admit an analytical solution in terms of conic sections. However, the general three-body problem does not possess a closed-form analytical solution for arbitrary initial conditions.

The addition of a third gravitating body introduces coupled interactions between all three masses. The resulting dynamics can exhibit complex orbital evolution, close encounters, orbital exchanges, and chaotic behaviour.

This project numerically investigates these dynamics by solving the equations of motion for three bodies in three-dimensional Cartesian space.

The simulator is built entirely using the Python standard library, without NumPy or external numerical computing packages.

---

## 2. Physical Model

### 2.1 Newton's Law of Universal Gravitation

The gravitational force between two point masses is described by Newton's law of universal gravitation:

```math
\mathbf{F}_{ij} \;=\; G \, \frac{m_i \, m_j}{|\mathbf{r}_j - \mathbf{r}_i|^3} \, (\mathbf{r}_j - \mathbf{r}_i)
```

where:

- $G$ is the universal gravitational constant.
- $m_i, \, m_j$ are the masses of the interacting bodies.
- $\mathbf{r}_i, \, \mathbf{r}_j$ are their position vectors.

The simulator uses:

```math
G \;=\; 6.6743 \times 10^{-11} \;\; \mathrm{m^3 \, kg^{-1} \, s^{-2}}
```

Each body experiences the gravitational influence of the other two bodies. For body 1, Newton's second law gives:

```math
m_1 \, \mathbf{a}_1 \;=\; \mathbf{F}_{12} + \mathbf{F}_{13}
```

Consequently,

```math
\mathbf{a}_1 \;=\; G \, m_2 \, \frac{\mathbf{r}_2 - \mathbf{r}_1}{|\mathbf{r}_2 - \mathbf{r}_1|^3} \;+\; G \, m_3 \, \frac{\mathbf{r}_3 - \mathbf{r}_1}{|\mathbf{r}_3 - \mathbf{r}_1|^3}
```

Equivalent expressions are evaluated for bodies 2 and 3.

### 2.2 Equations of Motion

The system is governed by:

```math
\frac{d^2\mathbf{r}_i}{dt^2} \;=\; \sum_{j \ne i} \; G \, m_j \, \frac{\mathbf{r}_j - \mathbf{r}_i}{|\mathbf{r}_j - \mathbf{r}_i|^3}
```

for $i = 1, 2, 3$.

The initial conditions consist of:

- Three masses.
- Three physical radii.
- Three initial position vectors.
- Three initial velocity vectors.

Each position and velocity is represented in three-dimensional Cartesian coordinates. The simulation uses SI units throughout:

| Quantity | SI unit |
| :--- | :--- |
| Mass | $\mathrm{kg}$ |
| Position | $\mathrm{m}$ |
| Velocity | $\mathrm{m/s}$ |
| Acceleration | $\mathrm{m/s^2}$ |
| Time | $\mathrm{s}$ |
| Energy | $\mathrm{J}$ |
| Linear momentum | $\mathrm{kg \cdot m/s}$ |
| Angular momentum | $\mathrm{kg \cdot m^2/s}$ |

### 2.3 Physical Assumptions

The physical model assumes:

1. The bodies interact exclusively through Newtonian gravitational attraction.
2. The system is isolated, with no external forces.
3. Gravitational interaction is instantaneous, as in classical Newtonian mechanics.
4. The bodies are represented as point masses for gravitational force calculations.
5. Physical radii are used separately to determine whether two bodies have collided.
6. The masses remain constant throughout the simulation.

---

## 3. Numerical Integration: Velocity Verlet Method

The equations of motion form a coupled system of second-order differential equations. Since arbitrary three-body configurations generally cannot be solved analytically, numerical integration is required.

This simulator employs the **Velocity Verlet integration algorithm**, a second-order integration scheme commonly used in classical mechanics and molecular dynamics.

### 3.1 Position Update

Starting from the position $\mathbf{r}_n$, velocity $\mathbf{v}_n$, and acceleration $\mathbf{a}_n$ at time $t_n$, the position is advanced by:

```math
\mathbf{r}_{n+1} \;=\; \mathbf{r}_n + \mathbf{v}_n \, \Delta t + \frac{1}{2} \, \mathbf{a}_n \, (\Delta t)^2
```

### 3.2 Recalculation of Acceleration

Once the new positions have been calculated, the gravitational accelerations are recalculated using the updated configuration:

```math
\mathbf{a}_{n+1} \;=\; \mathbf{a}(\mathbf{r}_{n+1})
```

This is particularly important in a three-body system because the gravitational acceleration of each body changes as all three bodies move.

### 3.3 Velocity Update

The velocity is then updated using the average of the initial and final accelerations:

```math
\mathbf{v}_{n+1} \;=\; \mathbf{v}_n + \frac{1}{2} \, (\mathbf{a}_n + \mathbf{a}_{n+1}) \, \Delta t
```

This completes one Velocity Verlet timestep.

### 3.4 Why Velocity Verlet?

Velocity Verlet is particularly useful in classical mechanics and gravitational simulations because:

- It is second-order accurate in timestep size.
- It uses both the initial and final accelerations.
- It treats positions and velocities consistently.
- With a fixed timestep, it is time-reversible for the usual position-dependent conservative force model.
- It generally exhibits favourable long-term energy behaviour compared with many basic integration schemes.

However, the use of Velocity Verlet does not guarantee an accurate trajectory for every timestep or every dynamical configuration. The simulator's adaptive timestep strategy also means that the usual fixed-timestep symplectic properties should not automatically be assumed for the complete adaptive integration.

---

## 4. Adaptive Timestep Control

A fixed timestep is not necessarily suitable for a three-body system. When bodies are widely separated, their accelerations may change relatively slowly. During a close encounter, however, gravitational acceleration can change rapidly. A timestep that is adequate during the former situation may be insufficient during the latter.

The simulator therefore implements adaptive timestep control.

### 4.1 Step Comparison

For every proposed timestep $\Delta t$, the simulator calculates the system's evolution using two different integration paths:

- **Path A:** One full Velocity Verlet step of duration $\Delta t$.
- **Path B:** Two consecutive Velocity Verlet steps, each of duration $\Delta t / 2$.

The resulting positions and velocities are compared, and the accepted state is the result obtained from the two half-steps.

### 4.2 Error Estimation

The difference between the two integration paths is calculated using mass-weighted RMS position and velocity differences. The differences are normalised using characteristic position and velocity scales measured relative to the initial centre-of-mass frame.

The resulting estimate is:

```math
e_{\mathrm{raw}} \;=\; \max(e_r, \; e_v)
```

where:

- $e_r$ is the normalised RMS position difference.
- $e_v$ is the normalised RMS velocity difference.

The larger of the two is used to classify the proposed timestep.

### 4.3 Adaptive Thresholds

The implementation uses:

```math
e_1 = 10^{-7}, \qquad\quad e_2 = 10^{-6}
```

The timestep is classified as follows:

| Estimated error | Action |
| :--- | :--- |
| $e_{\mathrm{raw}} > 10^{-6}$ | Reject the step and reduce the timestep |
| $10^{-7} < e_{\mathrm{raw}} \le 10^{-6}$ | Accept the step without increasing the next timestep |
| $e_{\mathrm{raw}} \le 10^{-7}$ | Accept the step and consider increasing the next timestep |

The timestep is also constrained by user-specified minimum and maximum values. The implementation reduces rejected timesteps by a factor of two. Following a sufficiently accurate accepted step, it may increase the next timestep, subject to the configured maximum.

> **Important:** This error estimate is a local comparison between two numerical approximations. It is not a rigorous bound on the accumulated global trajectory error.

---

## 5. Conservation Laws and Numerical Diagnostics

An isolated Newtonian gravitational system obeys several conservation laws. These provide useful physical consistency checks for the numerical solution. The simulator evaluates the following quantities.

### 5.1 Total Mechanical Energy

The total mechanical energy is:

```math
E \;=\; K + U
```

where the total kinetic energy is:

```math
K \;=\; \sum_{i=1}^{3} \, \frac{1}{2} \, m_i \, |\mathbf{v}_i|^2
```

and the total gravitational potential energy is:

```math
U \;=\; -G \left( \frac{m_1 m_2}{r_{12}} + \frac{m_1 m_3}{r_{13}} + \frac{m_2 m_3}{r_{23}} \right)
```

For an isolated system, total mechanical energy should remain constant. Numerical integration introduces deviations from exact conservation, which are monitored by the simulator.

### 5.2 Linear Momentum

The total linear momentum is:

```math
\mathbf{P} \;=\; \sum_{i=1}^{3} \, m_i \, \mathbf{v}_i
```

Internal gravitational forces occur in equal and opposite pairs, so the total linear momentum of an isolated system should be conserved.

### 5.3 Angular Momentum

The total angular momentum is evaluated relative to the system's centre of mass:

```math
\mathbf{L} \;=\; \sum_{i=1}^{3} \, (\mathbf{r}_i - \mathbf{r}_{\mathrm{COM}}) \times m_i \, (\mathbf{v}_i - \mathbf{v}_{\mathrm{COM}})
```

In an isolated system with central gravitational forces, total angular momentum is conserved.

### 5.4 Centre of Mass

The centre-of-mass position and velocity are:

```math
\mathbf{r}_{\mathrm{COM}} \;=\; \frac{\sum_i m_i \, \mathbf{r}_i}{\sum_i m_i}, \qquad\quad \mathbf{v}_{\mathrm{COM}} \;=\; \frac{\sum_i m_i \, \mathbf{v}_i}{\sum_i m_i}
```

With no external forces, the centre of mass should move with uniform velocity:

```math
\mathbf{r}_{\mathrm{COM}}(t) \;=\; \mathbf{r}_{\mathrm{COM}}(0) + \mathbf{v}_{\mathrm{COM}}(0) \, t
```

The simulator checks this expected motion.

### 5.5 Conservation-Based Step Acceptance

A candidate timestep must also satisfy the implementation's energy, linear momentum, angular momentum, and centre-of-mass checks. If a check fails, the timestep is reduced and the candidate step is recalculated.

> **Note:** These checks are numerical acceptance criteria, not proof that the resulting trajectory is physically exact.

---

## 6. Collision Detection

Each body is assigned a physical radius. A collision between bodies $i$ and $j$ is registered when:

```math
|\mathbf{r}_i - \mathbf{r}_j| \;\le\; R_i + R_j
```

where $R_i$ and $R_j$ are the physical radii.

When a collision is detected, the simulation terminates and records the bodies involved and the termination state. The current implementation does not model the physical aftermath of a collision.

---

## 7. Numerical Failure Detection

The simulator monitors numerical states to avoid continuing an integration when the calculation becomes invalid or cannot satisfy its configured criteria.

Examples include:

- Non-finite position or velocity components.
- Zero separation between bodies.
- Non-finite separations.
- Non-finite elapsed time or timestep.
- A timestep that is not positive.
- Floating-point precision becoming insufficient to advance elapsed simulation time.
- An adaptive error estimate that is not finite.
- Reaching the configured minimum timestep before a step can be accepted.

A simulation may therefore terminate with a `Numerical Error` status instead of producing a potentially unreliable continuation.

---

## 8. Testing and Development

The simulator was evaluated using a structured campaign covering 17 physical and mathematical scenarios, including:

- Known mathematical configurations.
- Idealised astronomical configurations.
- Close gravitational encounters.
- Special three-body configurations.

The campaign evaluated multiple simulation durations and minimum-timestep settings.

### Campaign Summary

| Metric | Result |
| :--- | ---: |
| Configuration rows | 833 |
| Actual integrations | 110 |
| Completed simulations | 101 |
| Collision terminations | 3 |
| Numerical Error terminations | 6 |
| Accepted integration steps | 7,548,267 |
| Rejected integration steps | 87 |
| Campaign runtime | ~23 min 17 s |

- The **six numerical-error terminations** occurred in demanding unequal-mass central-encounter configurations where the minimum timestep was reached.
- The **three collision terminations** corresponded to scenarios in which collision was the expected physical outcome.
- The campaign also evaluated conservation diagnostics and comparisons with analytical reference configurations where applicable.

A successful completion indicates that the requested integration interval was reached. It does not, by itself, establish the accuracy of every computed trajectory.

---

## 9. Physical and Numerical Limitations

The simulator is an implementation of a simplified Newtonian gravitational model. Its results must be interpreted within the assumptions and numerical limitations described below.

### 9.1 Newtonian Gravity

The simulator uses Newton's law of universal gravitation. It does not solve Einstein's field equations or include relativistic corrections.

Consequently, it does not accurately model systems in which relativistic effects are significant, such as:

- Orbits close to compact objects.
- Strong-field gravitational interactions.
- Relativistic perihelion precession.
- Gravitational time dilation.
- Gravitational radiation and orbital energy loss.

The Schwarzschild-radius check is an input validation measure, not a relativistic gravitational model.

### 9.2 Point-Mass Approximation

Gravitational forces are calculated using point-mass equations. The simulator does not account for:

- Internal density distributions.
- Non-spherical mass distributions.
- Rotational deformation.
- Tidal deformation and tidal heating.
- Mass transfer or changes in body mass.

Physical radii are used for collision detection, but do not modify the gravitational force law.

### 9.3 Collision Detection Resolution

Collision detection is performed using the positions at accepted integration endpoints. A sufficiently fast body could theoretically pass through another body's collision radius between two accepted endpoints without an overlap being detected.

This is a limitation of endpoint-based collision checking. The simulator does not currently implement continuous collision detection or interpolation-based collision-time localisation.

### 9.4 Close Encounters and Near-Singular Behaviour

Newtonian gravitational acceleration increases rapidly as separation decreases:

```math
|\mathbf{a}| \;\propto\; \frac{1}{r^2}
```

As two bodies approach one another, the acceleration and its rate of change can become very large, requiring extremely small integration timesteps. While the adaptive timestep mechanism attempts to respond to this behaviour, sufficiently demanding encounters can require a timestep smaller than the configured minimum. In such cases, the simulation terminates with `Numerical Error: Minimum Timestep Reached`.

### 9.5 Chaotic Sensitivity to Initial Conditions

The three-body problem can exhibit chaotic dynamics. Small differences in initial positions, velocities, or numerical approximations may grow substantially over time.

Consequently, two simulations with slightly different initial conditions can eventually produce substantially different trajectories. A trajectory that diverges from an analytical reference does not necessarily indicate an incorrect gravitational force calculation; it may also reflect the dynamical instability of the configuration and accumulated numerical error.

### 9.6 Long-Term Numerical Accuracy

Velocity Verlet is a second-order integration scheme, but numerical error can accumulate over long integrations. Conservation of total energy, linear momentum, and angular momentum provides useful diagnostics, but these quantities alone cannot establish the accuracy of the computed orbital trajectories.

A simulation may conserve energy relatively well while still exhibiting significant phase error or divergence in its orbital configuration.

### 9.7 Floating-Point Precision

The simulator uses Python floating-point arithmetic. Finite numerical precision can affect calculations involving:

- Very large absolute coordinates.
- Extremely small separations.
- Large differences in mass.
- Very small timesteps relative to elapsed simulation time.

If the proposed timestep is too small to change the floating-point representation of elapsed time, the simulator terminates with `Time unable to advance`.

### 9.8 No Automatic Ejection Detection

The simulator does not currently implement a dedicated ejection-detection algorithm. A body travelling far away from the other two bodies is not automatically classified as ejected; the simulation continues to integrate the three-body system unless another termination condition is encountered.

### 9.9 Idealised Astronomical Configurations

Astronomical scenarios used during testing are idealised initial-value problems. They should not be interpreted as high-precision predictions of real planetary or satellite ephemerides. The simulator does not include all physical effects relevant to real astronomical systems, including relativistic corrections, non-spherical gravitational fields, additional bodies, and external perturbations.

---

## 10. Expected Numerical Errors and Termination Conditions

The following outcomes are possible and should not automatically be interpreted as software defects.

| Status / condition | Physical or numerical interpretation |
| :--- | :--- |
| `Completed` | The requested simulation duration was reached. |
| `Collision` | Two bodies reached an overlapping physical-radius configuration at a checked integration endpoint. |
| `Minimum Timestep Reached` | The numerical criteria could not be satisfied without reducing the timestep below the permitted minimum. |
| `Separation between bodies is zero` | A pair of bodies has identical numerical position vectors, making the point-mass force calculation singular. |
| `Separation is infinite` | The computed separation is outside the finite representable floating-point range. |
| `Position Vectors infinite` | At least one position component is non-finite. |
| `Velocity Vectors infinite` | At least one velocity component is non-finite. |
| `Timestep is not positive` | An invalid non-positive timestep was encountered. |
| `Time unable to advance` | The timestep is too small to change the floating-point value of elapsed time. |
| `Adaptive error estimate is not finite` | The full-step versus half-step comparison produced a non-finite error estimate. |

> **Important Distinction:** A `Numerical Error` termination means the simulator could not safely continue under its configured numerical conditions—it does not necessarily mean that the underlying physical system has no solution. Similarly, `Completed` means that the requested time interval was integrated, not that the trajectory is guaranteed to be exact.

---

## 11. Project Structure

```text
3D-Newtonian-Three-Body-Simulator/
│
├── README.md
├── LICENSE
├── .gitignore
│
├── src/
│   └── three_body_simulator.py
│
└── notebooks/
    └── development_and_testing.ipynb
```

---

## 12. Requirements and Execution

### Requirements

- **Python 3**
- **Standard Python libraries only** (no NumPy, SciPy, or other third-party numerical packages are required).

### Execution

From the project directory, run:

```bash
python src/three_body_simulator.py
```

The program launches an interactive interface that requests the masses, radii, initial positions, initial velocities, and simulation time settings. Simulation results are displayed and exported to CSV files in the `Simulation_Outputs` directory.

---

## 13. Project Scope

This project is an educational and experimental scientific computing implementation of the classical Newtonian three-body problem.

Its primary objectives are to:

- Implement the gravitational equations of motion in three dimensions.
- Investigate numerical integration using Velocity Verlet.
- Implement adaptive timestep control.
- Monitor conservation laws and numerical consistency.
- Explore the behaviour and limitations of numerical solutions to coupled gravitational systems.

It is not intended to replace specialised astrophysical simulation packages or provide precision ephemeris predictions.

---

## Author

**Satya Sai Charith Pallavajula**  
*Version 1.0*
