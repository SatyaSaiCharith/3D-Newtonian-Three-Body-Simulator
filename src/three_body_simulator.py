import math
import csv
import os
from datetime import datetime

# Physical constants in SI units.
G = 6.6743e-11
c = 299792458


class Vector:
    """Represents a three-dimensional vector.

        Supports vector arithmetic, magnitude, distance, dot product, cross
        product, and finite-value checks.
    """
    def __init__(self, x, y, z):
        """Initialises a vector with its Cartesian components.

            Args:
                x (float): x-component.
                y (float): y-component.
                z (float): z-component.
        """
        self.x = x
        self.y = y
        self.z = z

    def __add__(self, other):
        """Adds another vector component-wise.

            Args:
                other (Vector): Vector to add.

            Returns:
                Vector: Sum of the two vectors.
        """
        return Vector(
            self.x + other.x,
            self.y + other.y,
            self.z + other.z
        )

    def __mul__(self, scalar):
        """Multiplies each component by a scalar.

            Args:
                scalar (float): Scalar multiplier.

            Returns:
                Vector: Scaled vector.
        """
        return Vector(
            self.x * scalar,
            self.y * scalar,
            self.z * scalar
        )

    def __rmul__(self, scalar):
        """Supports scalar multiplication from the left.

            Args:
                scalar (float): Scalar multiplier.

            Returns:
                Vector: Scaled vector.
        """
        return self * scalar

    def __sub__(self, other):
        """Subtracts another vector component-wise.

            Args:
                other (Vector): Vector to subtract.

            Returns:
                Vector: Difference between the vectors.
        """
        return Vector(
            self.x - other.x,
            self.y - other.y,
            self.z - other.z
        )

    def magnitude(self):
        """Calculates the Euclidean magnitude of the vector.

            Returns:
                float: Vector magnitude, in the corresponding units.
        """
        return math.hypot(self.x, self.y, self.z)

    def __truediv__(self, scalar):
        """Divides each component by a scalar.

            Args:
                scalar (float): Divisor.

            Returns:
                Vector: Scaled vector.
        """
        return Vector(
            self.x / scalar,
            self.y / scalar,
            self.z / scalar
        )

    def __repr__(self):
        """Returns a Cartesian unit-vector representation.

            Returns:
                str: Formatted representation of the vector.
        """
        return f"{self.x}î + {self.y}ĵ + {self.z}k̂"

    @staticmethod
    def distance(vector_1, vector_2):
        """Calculates the distance between two vectors.

            Args:
                vector_1 (Vector): First vector.
                vector_2 (Vector): Second vector.

            Returns:
                float: Euclidean distance, in the corresponding units.
        """
        displacement = vector_1 - vector_2
        return displacement.magnitude()

    @staticmethod
    def dot(vector_1, vector_2):
        """Calculates the dot product of two vectors.

            Args:
                vector_1 (Vector): First vector.
                vector_2 (Vector): Second vector.

            Returns:
                float: Scalar dot product.
        """
        return (
            (vector_1.x * vector_2.x)
            + (vector_1.y * vector_2.y)
            + (vector_1.z * vector_2.z)
        )

    @staticmethod
    def cross(vector_1, vector_2):
        """Calculates the cross product of two vectors.

            Args:
                vector_1 (Vector): First vector.
                vector_2 (Vector): Second vector.

            Returns:
                Vector: Cross product, perpendicular to both input vectors.
        """
        x = (vector_1.y * vector_2.z) - (vector_1.z * vector_2.y)
        y = (vector_1.z * vector_2.x) - (vector_1.x * vector_2.z)
        z = (vector_1.x * vector_2.y) - (vector_1.y * vector_2.x)

        return Vector(x, y, z)

    @staticmethod
    def is_finite(vector):
        """Checks whether all vector components are finite.

            Args:
                vector (Vector): Vector to check.

            Returns:
                bool: True if every component is finite; otherwise False.
        """
        return (
            math.isfinite(vector.x)
            and math.isfinite(vector.y)
            and math.isfinite(vector.z)
        )


def gravity_engine(
    m_1, m_2, m_3,
    r_1, r_2, r_3
):
    """Calculates the gravitational acceleration of all three bodies.

        Args:
            m_1, m_2, m_3 (float): Body masses, in kilograms.
            r_1, r_2, r_3 (Vector): Body position vectors, in metres.

        Returns:
            tuple[Vector, Vector, Vector]: Accelerations of bodies 1, 2, and 3,
            in metres per second squared.

        Notes:
            Uses Newton's law of universal gravitation with pairwise
            interactions.
    """
    r_12_sc = Vector.distance(r_1, r_2)
    r_23_sc = Vector.distance(r_2, r_3)
    r_13_sc = Vector.distance(r_1, r_3)

    # Sum the gravitational contributions from the other two bodies.
    a_1 = G * (
        (m_2 / (r_12_sc ** 3) * (r_2 - r_1))
        + (m_3 / (r_13_sc ** 3) * (r_3 - r_1))
    )

    a_2 = G * (
        (m_1 / (r_12_sc ** 3) * (r_1 - r_2))
        + (m_3 / (r_23_sc ** 3) * (r_3 - r_2))
    )

    a_3 = G * (
        (m_1 / (r_13_sc ** 3) * (r_1 - r_3))
        + (m_2 / (r_23_sc ** 3) * (r_2 - r_3))
    )

    return a_1, a_2, a_3


def motion_engine(
    m_1, m_2, m_3,
    r_1, r_2, r_3,
    v_1, v_2, v_3,
    t
):
    """Advances the three-body system by one Velocity-Verlet timestep.

        Args:
            m_1, m_2, m_3 (float): Body masses, in kilograms.
            r_1, r_2, r_3 (Vector): Initial positions, in metres.
            v_1, v_2, v_3 (Vector): Initial velocities, in metres per second.
            t (float): Timestep, in seconds.

        Returns:
            tuple: Three updated positions, three updated velocities, a status,
            and details. On a zero-separation numerical error, the six state
            values are None and the status is "Numerical Error".

        Notes:
            Positions are advanced using the initial accelerations. Velocities
            are then updated using the average of the initial and final
            accelerations.
    """
    r_12_sc = Vector.distance(r_1, r_2)
    r_23_sc = Vector.distance(r_2, r_3)
    r_13_sc = Vector.distance(r_1, r_3)

    if r_12_sc == 0 or r_23_sc == 0 or r_13_sc == 0:
        return (
            None, None, None, None, None, None,
            "Numerical Error",
            "Separation between bodies is zero"
        )

    # Evaluate accelerations at the beginning of the timestep.
    a_1_initial, a_2_initial, a_3_initial = gravity_engine(
        m_1, m_2, m_3,
        r_1, r_2, r_3
    )

    r_1_new = r_1 + (v_1 * t) + (0.5 * a_1_initial * (t ** 2))
    r_2_new = r_2 + (v_2 * t) + (0.5 * a_2_initial * (t ** 2))
    r_3_new = r_3 + (v_3 * t) + (0.5 * a_3_initial * (t ** 2))

    r_12_sc = Vector.distance(r_1_new, r_2_new)
    r_23_sc = Vector.distance(r_2_new, r_3_new)
    r_13_sc = Vector.distance(r_1_new, r_3_new)

    if r_12_sc == 0 or r_23_sc == 0 or r_13_sc == 0:
        return (
            None, None, None, None, None, None,
            "Numerical Error",
            "Separation between bodies is zero"
        )

    # Recalculate acceleration at the updated positions.
    a_1_new, a_2_new, a_3_new = gravity_engine(
        m_1, m_2, m_3,
        r_1_new, r_2_new, r_3_new
    )

    # Average initial and final accelerations for the velocity update.
    v_1_new = v_1 + (0.5 * (a_1_initial + a_1_new) * t)
    v_2_new = v_2 + (0.5 * (a_2_initial + a_2_new) * t)
    v_3_new = v_3 + (0.5 * (a_3_initial + a_3_new) * t)

    return (
        r_1_new, r_2_new, r_3_new,
        v_1_new, v_2_new, v_3_new,
        None, None
    )


def total_kinetic_energy(
    m_1, m_2, m_3,
    v_1, v_2, v_3
):
    """Calculates the system's total kinetic energy.

        Args:
            m_1, m_2, m_3 (float): Body masses, in kilograms.
            v_1, v_2, v_3 (Vector): Body velocities, in metres per second.

        Returns:
            float: Total kinetic energy, in joules.
    """
    K_1 = 0.5 * m_1 * Vector.dot(v_1, v_1)
    K_2 = 0.5 * m_2 * Vector.dot(v_2, v_2)
    K_3 = 0.5 * m_3 * Vector.dot(v_3, v_3)

    K = K_1 + K_2 + K_3

    return K


def total_potential_energy(
    m_1, m_2, m_3,
    r_1, r_2, r_3
):
    """Calculates the system's total gravitational potential energy.

        Args:
            m_1, m_2, m_3 (float): Body masses, in kilograms.
            r_1, r_2, r_3 (Vector): Body positions, in metres.

        Returns:
            float: Total pairwise gravitational potential energy, in joules.
    """
    r_12_sc = Vector.distance(r_1, r_2)
    r_23_sc = Vector.distance(r_2, r_3)
    r_13_sc = Vector.distance(r_1, r_3)

    U = -G * (
        ((m_1 * m_2) / r_12_sc)
        + ((m_1 * m_3) / r_13_sc)
        + ((m_2 * m_3) / r_23_sc)
    )

    return U


def total_energy(
    m_1, m_2, m_3,
    r_1, r_2, r_3,
    v_1, v_2, v_3
):
    """Calculates the total mechanical energy of the system.

        Args:
            m_1, m_2, m_3 (float): Body masses, in kilograms.
            r_1, r_2, r_3 (Vector): Body positions, in metres.
            v_1, v_2, v_3 (Vector): Body velocities, in metres per second.

        Returns:
            float: Sum of kinetic and gravitational potential energy, in
            joules.
    """
    K = total_kinetic_energy(m_1, m_2, m_3, v_1, v_2, v_3)
    U = total_potential_energy(m_1, m_2, m_3, r_1, r_2, r_3)

    E = K + U

    return E


def total_linear_momentum(
    m_1, m_2, m_3,
    v_1, v_2, v_3
):
    """Calculates the system's total linear momentum.

        Args:
            m_1, m_2, m_3 (float): Body masses, in kilograms.
            v_1, v_2, v_3 (Vector): Body velocities, in metres per second.

        Returns:
            Vector: Total linear momentum, in kilogram metres per second.
    """
    P_1 = m_1 * v_1
    P_2 = m_2 * v_2
    P_3 = m_3 * v_3

    P = P_1 + P_2 + P_3

    return P


def total_angular_momentum(
    m_1, m_2, m_3,
    r_1, r_2, r_3,
    v_1, v_2, v_3
):
    """Calculates angular momentum about the system's centre of mass.

        Args:
            m_1, m_2, m_3 (float): Body masses, in kilograms.
            r_1, r_2, r_3 (Vector): Body positions, in metres.
            v_1, v_2, v_3 (Vector): Body velocities, in metres per second.

        Returns:
            Vector: Total angular momentum about the centre of mass, in
            kilogram square metres per second.
    """
    r_com = centre_of_mass_position(
        m_1, m_2, m_3,
        r_1, r_2, r_3
    )

    v_com = centre_of_mass_velocity(
        m_1, m_2, m_3,
        v_1, v_2, v_3
    )

    L_1 = Vector.cross(r_1 - r_com, m_1 * (v_1 - v_com))
    L_2 = Vector.cross(r_2 - r_com, m_2 * (v_2 - v_com))
    L_3 = Vector.cross(r_3 - r_com, m_3 * (v_3 - v_com))

    L = L_1 + L_2 + L_3

    return L


def centre_of_mass_position(
    m_1, m_2, m_3,
    r_1, r_2, r_3
):
    """Calculates the system's centre-of-mass position.

        Args:
            m_1, m_2, m_3 (float): Body masses, in kilograms.
            r_1, r_2, r_3 (Vector): Body positions, in metres.

        Returns:
            Vector: Centre-of-mass position, in metres.
    """
    r_com = (
        (m_1 * r_1) + (m_2 * r_2) + (m_3 * r_3)
    ) / (m_1 + m_2 + m_3)

    return r_com


def centre_of_mass_velocity(
    m_1, m_2, m_3,
    v_1, v_2, v_3
):
    """Calculates the system's centre-of-mass velocity.

        Args:
            m_1, m_2, m_3 (float): Body masses, in kilograms.
            v_1, v_2, v_3 (Vector): Body velocities, in metres per second.

        Returns:
            Vector: Centre-of-mass velocity, in metres per second.
    """
    v_com = (
        (m_1 * v_1) + (m_2 * v_2) + (m_3 * v_3)
    ) / (m_1 + m_2 + m_3)

    return v_com


def centre_of_mass_motion_check(
    m_1, m_2, m_3,
    r_1, r_2, r_3,
    v_1, v_2, v_3,
    r_1_new, r_2_new, r_3_new,
    t
):
    """Checks whether the centre of mass follows uniform linear motion.

        Args:
            m_1, m_2, m_3 (float): Body masses, in kilograms.
            r_1, r_2, r_3 (Vector): Current positions, in metres.
            v_1, v_2, v_3 (Vector): Current velocities, in metres per second.
            r_1_new, r_2_new, r_3_new (Vector): Candidate positions, in metres.
            t (float): Timestep, in seconds.

        Returns:
            bool: True if the normalised centre-of-mass displacement error is
            within the configured tolerance; otherwise False.

        Notes:
            Returns False if the mass-weighted RMS position scale is zero.
    """
    r_com_current = centre_of_mass_position(
        m_1, m_2, m_3,
        r_1, r_2, r_3
    )

    v_com = centre_of_mass_velocity(
        m_1, m_2, m_3,
        v_1, v_2, v_3
    )

    # With no external force, the centre of mass should move uniformly.
    r_com_predicted = r_com_current + (v_com * t)

    r_com_simulated = centre_of_mass_position(
        m_1, m_2, m_3,
        r_1_new, r_2_new, r_3_new
    )

    delta_r_com = Vector.distance(
        r_com_simulated,
        r_com_predicted
    )

    d_1 = r_1 - r_com_current
    d_2 = r_2 - r_com_current
    d_3 = r_3 - r_com_current

    r_rms = math.sqrt(
        (
            (m_1 * Vector.dot(d_1, d_1))
            + (m_2 * Vector.dot(d_2, d_2))
            + (m_3 * Vector.dot(d_3, d_3))
        )
        / (m_1 + m_2 + m_3)
    )

    if r_rms == 0:
        return False

    e_com = delta_r_com / r_rms

    return e_com <= 1e-6


def error_engine(
    m_1, m_2, m_3,
    state_initial, state_full, state_half,
    t
):
    """Estimates a timestep's numerical error using two integration paths.

        Args:
            m_1, m_2, m_3 (float): Body masses, in kilograms.
            state_initial (list): Initial positions and velocities.
            state_full (list): State after one full timestep.
            state_half (list): State after two consecutive half timesteps.
            t (float): Full timestep, in seconds.

        Returns:
            float: Maximum of the normalised position and velocity RMS
            differences. Returns infinity if the position scale is zero.

        Notes:
            The comparison uses mass-weighted RMS scales relative to the
            initial centre-of-mass frame.
    """
    (
        r_1_initial, r_2_initial, r_3_initial,
        v_1_initial, v_2_initial, v_3_initial
    ) = state_initial

    (
        r_1_full, r_2_full, r_3_full,
        v_1_full, v_2_full, v_3_full
    ) = state_full

    (
        r_1_half, r_2_half, r_3_half,
        v_1_half, v_2_half, v_3_half
    ) = state_half

    r_com = centre_of_mass_position(
        m_1, m_2, m_3,
        r_1_initial, r_2_initial, r_3_initial
    )

    v_com = centre_of_mass_velocity(
        m_1, m_2, m_3,
        v_1_initial, v_2_initial, v_3_initial
    )

    # Compare one full step against two half steps to estimate error.
    delta_r_1 = Vector.distance(r_1_full, r_1_half)
    delta_r_2 = Vector.distance(r_2_full, r_2_half)
    delta_r_3 = Vector.distance(r_3_full, r_3_half)

    delta_v_1 = Vector.distance(v_1_full, v_1_half)
    delta_v_2 = Vector.distance(v_2_full, v_2_half)
    delta_v_3 = Vector.distance(v_3_full, v_3_half)

    r_rms = math.sqrt(
        (
            (m_1 * Vector.dot(r_1_initial - r_com, r_1_initial - r_com))
            + (m_2 * Vector.dot(r_2_initial - r_com, r_2_initial - r_com))
            + (m_3 * Vector.dot(r_3_initial - r_com, r_3_initial - r_com))
        )
        / (m_1 + m_2 + m_3)
    )

    if r_rms == 0:
        return math.inf

    v_rms = math.sqrt(
        (
            (m_1 * Vector.dot(v_1_initial - v_com, v_1_initial - v_com))
            + (m_2 * Vector.dot(v_2_initial - v_com, v_2_initial - v_com))
            + (m_3 * Vector.dot(v_3_initial - v_com, v_3_initial - v_com))
        )
        / (m_1 + m_2 + m_3)
    )

    if v_rms == 0:
        v_rms = r_rms / t

    delta_r_rms = math.sqrt(
        (
            (m_1 * (delta_r_1 ** 2))
            + (m_2 * (delta_r_2 ** 2))
            + (m_3 * (delta_r_3 ** 2))
        )
        / (m_1 + m_2 + m_3)
    )

    delta_v_rms = math.sqrt(
        (
            (m_1 * (delta_v_1 ** 2))
            + (m_2 * (delta_v_2 ** 2))
            + (m_3 * (delta_v_3 ** 2))
        )
        / (m_1 + m_2 + m_3)
    )

    # Normalise position and velocity differences before combining them.
    e_r = delta_r_rms / r_rms
    e_v = delta_v_rms / v_rms

    e_raw = max(e_r, e_v)

    return e_raw


def collision_detector(
    r_1, r_2, r_3,
    R_1, R_2, R_3
):
    """Checks whether any pair of bodies overlaps.

        Args:
            r_1, r_2, r_3 (Vector): Body positions, in metres.
            R_1, R_2, R_3 (float): Physical body radii, in metres.

        Returns:
            tuple: (True, body_pair) for the first detected collision, or
            (False, None) if no collision is detected.
    """
    r_12_sc = Vector.distance(r_1, r_2)
    r_23_sc = Vector.distance(r_2, r_3)
    r_13_sc = Vector.distance(r_1, r_3)

    # A collision occurs when centre separation is no greater than the sum
    # of the bodies' physical radii.
    if r_12_sc <= (R_1 + R_2):
        return True, (1, 2)
    elif r_23_sc <= (R_2 + R_3):
        return True, (2, 3)
    elif r_13_sc <= (R_1 + R_3):
        return True, (1, 3)
    else:
        return False, None


def numerical_failure_detector(
    r_1, r_2, r_3,
    v_1, v_2, v_3,
    T, t, check_time_advance=True
):
    """Checks the current state for invalid numerical conditions.

        Args:
            r_1, r_2, r_3 (Vector): Body positions, in metres.
            v_1, v_2, v_3 (Vector): Body velocities, in metres per second.
            T (float): Elapsed simulation time, in seconds.
            t (float): Proposed timestep, in seconds.
            check_time_advance (bool): Whether to check that adding the
                timestep changes the elapsed-time value.

        Returns:
            tuple: Boolean validity status and a descriptive details string.
    """
    if not (
        Vector.is_finite(r_1)
        and Vector.is_finite(r_2)
        and Vector.is_finite(r_3)
    ):
        return False, "Position Vectors infinite"

    elif not (
        Vector.is_finite(v_1)
        and Vector.is_finite(v_2)
        and Vector.is_finite(v_3)
    ):
        return False, "Velocity Vectors infinite"

    r_12_sc = Vector.distance(r_1, r_2)
    r_23_sc = Vector.distance(r_2, r_3)
    r_13_sc = Vector.distance(r_1, r_3)

    if not (r_12_sc > 0 and r_23_sc > 0 and r_13_sc > 0):
        return False, "Separation between bodies is zero"

    elif not (
        math.isfinite(r_12_sc)
        and math.isfinite(r_23_sc)
        and math.isfinite(r_13_sc)
    ):
        return False, "Separation is infinite"

    elif not math.isfinite(T):
        return False, "Elapsed time is infinite"

    elif not math.isfinite(t):
        return False, "Timestep is infinite"

    elif t <= 0:
        return False, "Timestep is not positive"

    elif check_time_advance and T + t == T:
        return False, "Time unable to advance"

    else:
        return True, "No numerical failure"


def time_step_advancer(
    m_1, m_2, m_3,
    r_1, r_2, r_3,
    v_1, v_2, v_3,
    t
):
    """Compares a full step with two half steps and classifies the result.

        Args:
            m_1, m_2, m_3 (float): Body masses, in kilograms.
            r_1, r_2, r_3 (Vector): Initial positions, in metres.
            v_1, v_2, v_3 (Vector): Initial velocities, in metres per second.
            t (float): Proposed timestep, in seconds.

        Returns:
            tuple: Candidate state, step status, and error estimate. Status 0
            rejects the step, status 1 accepts it at the current timestep, and
            status 2 accepts it with the option to increase the next timestep.
            A numerical failure returns None as the candidate state.

        Notes:
            The accepted candidate is the state obtained from two half steps.
    """
    # Keep the initial state so both integration paths start identically.
    state_initial = [
        r_1, r_2, r_3,
        v_1, v_2, v_3
    ]

    (
        r_1_full, r_2_full, r_3_full,
        v_1_full, v_2_full, v_3_full,
        status, details
    ) = motion_engine(
        m_1, m_2, m_3,
        r_1, r_2, r_3,
        v_1, v_2, v_3,
        t
    )

    if status == "Numerical Error":
        return None, status, details

    state_full = [
        r_1_full, r_2_full, r_3_full,
        v_1_full, v_2_full, v_3_full
    ]

    (
        r_1_half_1, r_2_half_1, r_3_half_1,
        v_1_half_1, v_2_half_1, v_3_half_1,
        status, details
    ) = motion_engine(
        m_1, m_2, m_3,
        r_1, r_2, r_3,
        v_1, v_2, v_3,
        (t / 2)
    )

    if status == "Numerical Error":
        return None, status, details

    (
        r_1_half_2, r_2_half_2, r_3_half_2,
        v_1_half_2, v_2_half_2, v_3_half_2,
        status, details
    ) = motion_engine(
        m_1, m_2, m_3,
        r_1_half_1, r_2_half_1, r_3_half_1,
        v_1_half_1, v_2_half_1, v_3_half_1,
        (t / 2)
    )

    if status == "Numerical Error":
        return None, status, details

    state_half = [
        r_1_half_2, r_2_half_2, r_3_half_2,
        v_1_half_2, v_2_half_2, v_3_half_2
    ]

    e_raw = error_engine(
        m_1, m_2, m_3,
        state_initial, state_full, state_half,
        t
    )

    # These thresholds classify whether the candidate step is rejected
    # or accepted.
    e_1 = 1e-7
    e_2 = 1e-6

    if not math.isfinite(e_raw):
        return None, "Numerical Error", "Adaptive error estimate is not finite"

    if e_raw > e_2:
        return None, 0, e_raw

    elif e_raw > e_1:
        return state_half, 1, e_raw

    else:
        return state_half, 2, e_raw


def energy_error_check(
    m_1, m_2, m_3,
    r_1, r_2, r_3,
    v_1, v_2, v_3,
    E_current, E_candidate
):
    """Checks the relative change in total mechanical energy.

        Args:
            m_1, m_2, m_3 (float): Body masses, in kilograms.
            r_1, r_2, r_3 (Vector): Current positions, in metres.
            v_1, v_2, v_3 (Vector): Current velocities, in metres per second.
            E_current (float): Current total energy, in joules.
            E_candidate (float): Candidate total energy, in joules.

        Returns:
            bool: True if the normalised energy change is within tolerance.
    """
    # Scale energy drift by the magnitudes of kinetic and potential energy.
    energy_scale = (
        abs(
            total_kinetic_energy(
                m_1, m_2, m_3,
                v_1, v_2, v_3
            )
        )
        + abs(
            total_potential_energy(
                m_1, m_2, m_3,
                r_1, r_2, r_3
            )
        )
    )

    delta_energy = abs(E_candidate - E_current)

    if energy_scale == 0:
        return delta_energy == 0

    e_energy = delta_energy / energy_scale

    return e_energy <= 1e-6


def linear_momentum_error_check(
    m_1, m_2, m_3,
    v_1, v_2, v_3,
    v_1_new, v_2_new, v_3_new,
    P_current, P_candidate
):
    """Checks the relative change in total linear momentum.

        Args:
            m_1, m_2, m_3 (float): Body masses, in kilograms.
            v_1, v_2, v_3 (Vector): Current velocities, in metres per second.
            v_1_new, v_2_new, v_3_new (Vector): Candidate velocities, in metres
                per second.
            P_current (Vector): Current total linear momentum.
            P_candidate (Vector): Candidate total linear momentum.

        Returns:
            bool: True if the normalised momentum change is within tolerance.
    """
    # Use the sum of individual magnitudes as the normalisation scale.
    initial_scale = (
        m_1 * v_1.magnitude()
        + (m_2 * v_2.magnitude())
        + (m_3 * v_3.magnitude())
    )

    candidate_scale = (
        m_1 * v_1_new.magnitude()
        + (m_2 * v_2_new.magnitude())
        + (m_3 * v_3_new.magnitude())
    )

    linear_momentum_scale = max(
        initial_scale,
        candidate_scale
    )

    delta_linear_momentum = (P_candidate - P_current).magnitude()

    if linear_momentum_scale == 0:
        return delta_linear_momentum == 0

    e_linear_momentum = delta_linear_momentum / linear_momentum_scale

    return e_linear_momentum <= 1e-10


def angular_momentum_error_check(
    m_1, m_2, m_3,
    r_1, r_2, r_3,
    r_1_new, r_2_new, r_3_new,
    v_1, v_2, v_3,
    v_1_new, v_2_new, v_3_new,
    L_current, L_candidate
):
    """Checks the relative change in angular momentum about the centre of mass.

        Args:
            m_1, m_2, m_3 (float): Body masses, in kilograms.
            r_1, r_2, r_3 (Vector): Current positions, in metres.
            r_1_new, r_2_new, r_3_new (Vector): Candidate positions, in metres.
            v_1, v_2, v_3 (Vector): Current velocities, in metres per second.
            v_1_new, v_2_new, v_3_new (Vector): Candidate velocities, in metres
                per second.
            L_current (Vector): Current total angular momentum.
            L_candidate (Vector): Candidate total angular momentum.

        Returns:
            bool: True if the normalised angular-momentum change is within
            tolerance.
    """
    r_com_current = centre_of_mass_position(
        m_1, m_2, m_3,
        r_1, r_2, r_3
    )

    v_com_current = centre_of_mass_velocity(
        m_1, m_2, m_3,
        v_1, v_2, v_3
    )

    L_1 = Vector.cross(
        r_1 - r_com_current,
        m_1 * (v_1 - v_com_current)
    )
    L_2 = Vector.cross(
        r_2 - r_com_current,
        m_2 * (v_2 - v_com_current)
    )
    L_3 = Vector.cross(
        r_3 - r_com_current,
        m_3 * (v_3 - v_com_current)
    )

    # Use the sum of individual magnitudes as the normalisation scale.
    initial_scale = (
        L_1.magnitude()
        + L_2.magnitude()
        + L_3.magnitude()
    )

    r_com_candidate = centre_of_mass_position(
        m_1, m_2, m_3,
        r_1_new, r_2_new, r_3_new
    )

    v_com_candidate = centre_of_mass_velocity(
        m_1, m_2, m_3,
        v_1_new, v_2_new, v_3_new
    )

    L_1_new = Vector.cross(
        r_1_new - r_com_candidate,
        m_1 * (v_1_new - v_com_candidate)
    )
    L_2_new = Vector.cross(
        r_2_new - r_com_candidate,
        m_2 * (v_2_new - v_com_candidate)
    )
    L_3_new = Vector.cross(
        r_3_new - r_com_candidate,
        m_3 * (v_3_new - v_com_candidate)
    )

    candidate_scale = (
        L_1_new.magnitude()
        + L_2_new.magnitude()
        + L_3_new.magnitude()
    )

    angular_momentum_scale = max(
        initial_scale,
        candidate_scale
    )

    delta_angular_momentum = (L_candidate - L_current).magnitude()

    if angular_momentum_scale == 0:
        return delta_angular_momentum == 0

    e_angular_momentum = delta_angular_momentum / angular_momentum_scale

    return e_angular_momentum <= 1e-10


def simulation_controller(
    m_1, m_2, m_3,
    R_1, R_2, R_3,
    r_1, r_2, r_3,
    v_1, v_2, v_3,
    T, t, t_min, t_max
):
    """Runs the adaptive three-body simulation and records its history.

        Args:
            m_1, m_2, m_3 (float): Body masses, in kilograms.
            R_1, R_2, R_3 (float): Physical body radii, in metres.
            r_1, r_2, r_3 (Vector): Initial positions, in metres.
            v_1, v_2, v_3 (Vector): Initial velocities, in metres per second.
            T (float): Requested total simulation runtime, in seconds.
            t (float): Initial timestep, in seconds.
            t_min (float): Minimum permitted timestep, in seconds.
            t_max (float): Maximum permitted timestep, in seconds.

        Returns:
            dict: Simulation history, final status, termination time, and
            details. The status is "Completed", "Collision", or
            "Numerical Error".

        Notes:
            Candidate steps are checked against energy, linear momentum,
            angular momentum, and centre-of-mass motion criteria before
            acceptance. Failed checks cause the timestep to be reduced.
    """
    # The history begins with the supplied initial conditions at time zero.
    t_elapsed = 0

    simulation_history = [
        {
            'Positions': [r_1, r_2, r_3],
            'Velocities': [v_1, v_2, v_3],
            'Time Elapsed': t_elapsed,
            'Timestep': 0
        }
    ]

    collision_check, collision_bodies = collision_detector(
        r_1, r_2, r_3,
        R_1, R_2, R_3
    )

    if not collision_check:
        status, details = numerical_failure_detector(
            r_1, r_2, r_3,
            v_1, v_2, v_3,
            t_elapsed, t
        )

        if not status:
            return {
                'History': simulation_history,
                'Status': 'Numerical Error',
                'Termination Time': t_elapsed,
                'Details': details
            }

        E_current = total_energy(
            m_1, m_2, m_3,
            r_1, r_2, r_3,
            v_1, v_2, v_3
        )

        P_current = total_linear_momentum(
            m_1, m_2, m_3,
            v_1, v_2, v_3
        )

        L_current = total_angular_momentum(
            m_1, m_2, m_3,
            r_1, r_2, r_3,
            v_1, v_2, v_3
        )

        simulation_history[0].update(
            {
                'Total Energy of System': E_current,
                'Total Linear Momentum of System': P_current,
                'Total Angular Momentum of System with respect to Centre of Mass': L_current,
                'Position of Centre of Mass': centre_of_mass_position(
                    m_1, m_2, m_3,
                    r_1, r_2, r_3
                ),
                'Velocity of Centre of Mass': centre_of_mass_velocity(
                    m_1, m_2, m_3,
                    v_1, v_2, v_3
                )
            }
        )

        while t_elapsed < T:
            t = min(t, T - t_elapsed)

            energy_check = False
            linear_momentum_check = False
            angular_momentum_check = False
            com_check = False

            # All conservation and centre-of-mass checks must pass
            # before acceptance.
            while not (
                energy_check
                and linear_momentum_check
                and angular_momentum_check
                and com_check
            ):
                step_status = 0

                # Retry rejected steps with a smaller timestep.
                while step_status == 0:
                    status, details = numerical_failure_detector(
                        r_1, r_2, r_3,
                        v_1, v_2, v_3,
                        t_elapsed, t
                    )

                    if not status:
                        return {
                            'History': simulation_history,
                            'Status': 'Numerical Error',
                            'Termination Time': t_elapsed,
                            'Details': details
                        }

                    state, step_status, e_current = time_step_advancer(
                        m_1, m_2, m_3,
                        r_1, r_2, r_3,
                        v_1, v_2, v_3, t
                    )

                    if step_status == "Numerical Error":
                        return {
                            'History': simulation_history,
                            'Status': 'Numerical Error',
                            'Termination Time': t_elapsed,
                            'Details': e_current
                        }

                    if step_status == 0:
                        t = t / 2

                        if t < t_min:
                            return {
                                'History': simulation_history,
                                'Status': 'Numerical Error',
                                'Termination Time': t_elapsed,
                                'Details': 'Minimum Timestep Reached'
                            }

                    else:
                        (
                            r_1_new, r_2_new, r_3_new,
                            v_1_new, v_2_new, v_3_new
                        ) = state

                        status, details = numerical_failure_detector(
                            r_1_new, r_2_new, r_3_new,
                            v_1_new, v_2_new, v_3_new,
                            t_elapsed + t, t,
                            False
                        )

                        if not status:
                            return {
                                'History': simulation_history,
                                'Status': 'Numerical Error',
                                'Termination Time': t_elapsed,
                                'Details': details
                            }

                E_candidate = total_energy(
                    m_1, m_2, m_3,
                    r_1_new, r_2_new, r_3_new,
                    v_1_new, v_2_new, v_3_new
                )

                P_candidate = total_linear_momentum(
                    m_1, m_2, m_3,
                    v_1_new, v_2_new, v_3_new
                )

                L_candidate = total_angular_momentum(
                    m_1, m_2, m_3,
                    r_1_new, r_2_new, r_3_new,
                    v_1_new, v_2_new, v_3_new
                )

                com_check = centre_of_mass_motion_check(
                    m_1, m_2, m_3,
                    r_1, r_2, r_3,
                    v_1, v_2, v_3,
                    r_1_new, r_2_new, r_3_new,
                    t
                )

                energy_check = energy_error_check(
                    m_1, m_2, m_3,
                    r_1, r_2, r_3,
                    v_1, v_2, v_3,
                    E_current, E_candidate
                )

                linear_momentum_check = linear_momentum_error_check(
                    m_1, m_2, m_3,
                    v_1, v_2, v_3,
                    v_1_new, v_2_new, v_3_new,
                    P_current, P_candidate
                )

                angular_momentum_check = angular_momentum_error_check(
                    m_1, m_2, m_3,
                    r_1, r_2, r_3,
                    r_1_new, r_2_new, r_3_new,
                    v_1, v_2, v_3,
                    v_1_new, v_2_new, v_3_new,
                    L_current, L_candidate
                )

                if not (
                    energy_check
                    and linear_momentum_check
                    and angular_momentum_check
                    and com_check
                ):
                    t = t / 2
                    step_status = 0

                    if t < t_min:
                        return {
                            'History': simulation_history,
                            'Status': 'Numerical Error',
                            'Termination Time': t_elapsed,
                            'Details': 'Minimum Timestep Reached'
                        }

            t_acc = t

            # Increase the next timestep only after a low-error accepted step.
            if step_status == 2:
                if e_current == 0:
                    step_factor = 2
                else:
                    step_factor = min(
                        2,
                        0.9 * ((1e-7 / e_current) ** (1 / 3))
                    )

                t = min(step_factor * t, t_max)

            t_elapsed = t_elapsed + t_acc

            r_1, r_2, r_3, v_1, v_2, v_3 = (
                r_1_new, r_2_new, r_3_new,
                v_1_new, v_2_new, v_3_new
            )

            E_current = E_candidate
            P_current = P_candidate
            L_current = L_candidate

            collision_check, collision_bodies = collision_detector(
                r_1, r_2, r_3,
                R_1, R_2, R_3
            )

            if not collision_check:
                history_entry = {
                    'Positions': [r_1, r_2, r_3],
                    'Velocities': [v_1, v_2, v_3],
                    'Time Elapsed': t_elapsed,
                    'Total Energy of System': E_candidate,
                    'Total Linear Momentum of System': P_candidate,
                    'Total Angular Momentum of System with respect to Centre of Mass':
                        L_current,
                    'Position of Centre of Mass': centre_of_mass_position(
                        m_1, m_2, m_3,
                        r_1, r_2, r_3
                    ),
                    'Velocity of Centre of Mass': centre_of_mass_velocity(
                        m_1, m_2, m_3,
                        v_1, v_2, v_3
                    ),
                    'Timestep': t_acc
                }

                simulation_history.append(history_entry)

            else:
                history_entry = {
                    'Positions': [r_1, r_2, r_3],
                    'Velocities': [v_1, v_2, v_3],
                    'Time Elapsed': t_elapsed,
                    'Timestep': t_acc                    
                }

                simulation_history.append(history_entry)

                return {
                    'History': simulation_history,
                    'Status': 'Collision',
                    'Termination Time': t_elapsed,
                    'Details': (
                        f'Between Bodies {collision_bodies} at time '
                        f'{t_elapsed} (See last entry)'
                    )
                }

    else:
        return {
            'History': simulation_history,
            'Status': 'Collision',
            'Termination Time': t_elapsed,
            'Details': (
                f'Between Bodies {collision_bodies} at time '
                f'{t_elapsed} (See last entry)'
            )
        }

    return {
        'History': simulation_history,
        'Status': 'Completed',
        'Termination Time': t_elapsed,
        'Details': None
    }


def schwarzschild_check(m, R):
    """Checks whether a body's radius is at or below its Schwarzschild radius.

        Args:
            m (float): Body mass, in kilograms.
            R (float): Body radius, in metres.

        Returns:
            bool: True if R is no greater than the Schwarzschild radius.
    """
    # Schwarzschild radius for a non-rotating, uncharged mass.
    R_s = 2 * G * m / (c ** 2)

    return R <= R_s


def numerical_input(variable_name, prompt, condition=None, error_statement=""):
    """Prompts repeatedly until the user enters a valid finite number.

        Args:
            variable_name (str): Name used in the validation message.
            prompt (str): Input prompt displayed to the user.
            condition (callable, optional): Additional validation condition.
            error_statement (str): Message displayed when validation fails.

        Returns:
            float: The validated numerical input.
    """
    while True:
        try:
            value = float(input(prompt))

            if math.isfinite(value):
                if condition is None or condition(value):
                    return value

                print(
                    f"Invalid input for {variable_name}! ",
                    error_statement
                )
                continue

            print(
                f"Invalid input for {variable_name}! "
                "Please enter a finite numerical value!"
            )

        except ValueError:
            print(
                f"Invalid input for {variable_name}! "
                "Please enter a numerical value!"
            )


def create_simulation_csv():
    """Creates a uniquely named CSV file for a simulation.

    Returns:
        tuple: CSV file path and CSV column names.
    """
    output_directory = os.path.join(
        os.getcwd(),
        "Simulation_Outputs"
    )

    os.makedirs(output_directory, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = f"Simulation_{timestamp}.csv"
    output_path = os.path.join(output_directory, filename)

    suffix = 1

    while os.path.exists(output_path):
        filename = f"Simulation_{timestamp}_{suffix}.csv"
        output_path = os.path.join(output_directory, filename)
        suffix += 1

    fieldnames = [
        "Time Elapsed",
        "Timestep",

        "Body 1 Position",
        "Body 1 Velocity",

        "Body 2 Position",
        "Body 2 Velocity",

        "Body 3 Position",
        "Body 3 Velocity",

        "Total Energy",
        "Linear Momentum",
        "Angular Momentum",
        "Centre of Mass Position",
        "Centre of Mass Velocity"
    ]

    return output_path, fieldnames


def write_simulation_csv(result, output_path, fieldnames):
    """Writes the simulation summary and recorded states to a CSV file.

    The CSV follows the same information structure as result_display().
    """
    with open(
        output_path,
        mode="w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(csv_file)

        # Simulation summary
        writer.writerow(["NEWTONIAN 3D THREE-BODY SIMULATOR"])
        writer.writerow(["SIMULATION STATUS", result["Status"]])
        writer.writerow(["TERMINATION TIME", result["Termination Time"]])
        writer.writerow(["DETAILS", result["Details"]])
        writer.writerow([])

        # History column headings
        writer.writerow(fieldnames)

        for index, history_entry in enumerate(result["History"]):

            positions = history_entry["Positions"]
            velocities = history_entry["Velocities"]

            row = [
                history_entry["Time Elapsed"],
                history_entry["Timestep"],

                str(positions[0]),
                str(velocities[0]),

                str(positions[1]),
                str(velocities[1]),

                str(positions[2]),
                str(velocities[2])
            ]

            # Match the existing display behaviour:
            # Collision's final entry has no diagnostics.
            # Numerical Error entries include diagnostics only when available.
            show_diagnostics = (
                "Total Energy of System" in history_entry
                and not (
                    result["Status"] == "Collision"
                    and index == len(result["History"]) - 1
                )
            )

            if show_diagnostics:
                row.extend([
                    str(history_entry["Total Energy of System"]),
                    str(history_entry["Total Linear Momentum of System"]),
                    str(history_entry[
                        "Total Angular Momentum of System with respect to Centre of Mass"
                    ]),
                    str(history_entry["Position of Centre of Mass"]),
                    str(history_entry["Velocity of Centre of Mass"])
                ])

            else:
                row.extend(["", "", "", "", ""])

            writer.writerow(row)

    return output_path


def result_display(result):
    """Displays the simulation summary and exports its history to CSV."""

    output_path, fieldnames = create_simulation_csv()

    write_simulation_csv(
        result,
        output_path,
        fieldnames
    )

    summary = f'''
==================================================
       NEWTONIAN 3D THREE-BODY SIMULATOR
==================================================

SIMULATION STATUS : {result['Status']}
TERMINATION TIME  : {result['Termination Time']} s
DETAILS           : {result['Details']}

CSV OUTPUT        : {output_path}

'''

    print(summary)

    history = result["History"]

    if not history:
        return

    # Display the initial and final states only.
    entries_to_display = [history[0]]

    if len(history) > 1:
        entries_to_display.append(history[-1])

    for index, history_entry in enumerate(entries_to_display):

        if index == 0:
            heading = "INITIAL STATE"
        else:
            heading = "FINAL STATE"

        positions = history_entry["Positions"]
        velocities = history_entry["Velocities"]

        output = f'''
    --------------------------------------------------
    {heading}
    TIME ELAPSED: {history_entry['Time Elapsed']} s
    --------------------------------------------------

    BODY 1
    Position : {positions[0]} m
    Velocity : {velocities[0]} m / s

    BODY 2
    Position : {positions[1]} m
    Velocity : {velocities[1]} m / s

    BODY 3
    Position : {positions[2]} m
    Velocity : {velocities[2]} m / s

'''

        show_diagnostics = (
            "Total Energy of System" in history_entry
            and not (
                result["Status"] == "Collision"
                and history_entry is history[-1]
            )
        )

        if show_diagnostics:
            output += f'''
    SYSTEM DIAGNOSTICS
    Total Energy            : {history_entry['Total Energy of System']} J
    Linear Momentum         : {history_entry['Total Linear Momentum of System']} kg m / s
    Angular Momentum        : {history_entry['Total Angular Momentum of System with respect to Centre of Mass']} kg m ^ 2 / s ^ 2
    Centre of Mass Position : {history_entry['Position of Centre of Mass']} m
    Centre of Mass Velocity : {history_entry['Velocity of Centre of Mass']} m / s

'''

        print(output)

    print("Complete simulation history saved to CSV.")


def newtonian_3d_3_body_simulator():
    """Runs the interactive three-dimensional three-body simulator.

        Collects and validates the masses, physical radii, initial position
        and velocity vectors, and simulation time settings of all three
        bodies. Checks each body's Schwarzschild radius before proceeding
        to the simulation and displaying its results.

        Invalid numerical inputs are rejected immediately. If a Schwarzschild
        radius check fails, all masses and physical radii must be re-entered.
    """
    
    info = """
    ============================================================
        3D NEWTONIAN THREE-BODY GRAVITATIONAL SIMULATOR
                            VERSION 1.0
    ============================================================

    ABOUT THE SIMULATOR

    Welcome!

    This program numerically simulates the gravitational motion
    of three bodies in three-dimensional space.

    Each body exerts a gravitational force on the other two.
    These mutual interactions determine how the positions and
    velocities of all three bodies change over time.

    The three-body problem is generally not analytically
    solvable for arbitrary initial conditions. Consequently,
    this simulator uses numerical methods to approximate the
    motion of the system over a specified period.

    HOW DOES IT WORK?

    The simulator uses Newton's law of universal gravitation
    to calculate the gravitational interactions between the
    three bodies.

    Their motion is subsequently calculated using the
    Velocity-Verlet numerical integration method.

    The simulator also incorporates several mechanisms to
    monitor and manage numerical accuracy and simulation
    reliability.

    FEATURES

    1. THREE-DIMENSIONAL MOTION
    Models the positions and velocities of all three bodies
    along the X, Y and Z axes.

    2. MUTUAL GRAVITATIONAL INTERACTIONS
    Calculates the gravitational attraction between every
    pair of bodies.

    3. VELOCITY-VERLET INTEGRATION
    Uses the Velocity-Verlet method to numerically evolve
    the system over time.

    4. ADAPTIVE TIMESTEP CONTROL
    Adjusts the integration timestep according to estimated
    numerical error.

    5. NUMERICAL ERROR ESTIMATION
    Compares results obtained using different timestep
    sizes to estimate local integration error.

    6. CONSERVATION MONITORING
    Tracks the system's total energy, linear momentum and
    angular momentum.

    7. COLLISION DETECTION
    Checks whether any two bodies physically collide.

    8. NUMERICAL FAILURE DETECTION
    Monitors for numerical conditions that could make the
    simulation unreliable or prevent its continuation.

    PHYSICAL ASSUMPTIONS AND LIMITATIONS

    This is a Newtonian gravitational simulator. It does not
    implement general relativity or relativistic corrections.

    The model does not account for tidal effects, atmospheric
    effects, radiation, or other complex astrophysical
    phenomena.

    The simulation considers exactly three mutually
    gravitating bodies, with their masses, physical radii,
    initial positions and initial velocities specified by
    the user.

    The calculated trajectories are numerical approximations.
    Their accuracy depends on the initial conditions, timestep
    settings and behaviour of the simulated system.

    The results should therefore be interpreted within the
    assumptions and limitations of the Newtonian model.

    ============================================================
                    INPUT REQUIREMENTS
    ============================================================

    The simulator will request the following information:

    1. BODY MASSES
    The mass of each of the three bodies.

    Unit: kilograms (kg)

    Constraint:
    - Must be finite and strictly positive.

    2. BODY PHYSICAL RADII
    The physical radius of each of the three bodies.

    Unit: metres (m)

    Constraint:
    - Must be finite and strictly positive.
    - Each body's physical radius must not be smaller
        than its Schwarzschild radius.
    - If any body fails this check, the masses and physical
        radii of all three bodies must be entered again.

    3. INITIAL POSITIONS
    The initial X, Y and Z coordinates of each body.

    Unit: metres (m)

    Constraints:
    - All coordinates must be finite numerical values.
    - Positive, negative and zero values are accepted.

    4. INITIAL VELOCITIES
    The initial X, Y and Z velocity components of each body.

    Unit: metres per second (m/s)

    Constraints:
    - All velocity components must be finite numerical
        values.
    - Positive, negative and zero values are accepted.

    5. TOTAL SIMULATION TIME (T)
    The total duration for which the system will be
    simulated.

    Unit: seconds (s)

    Constraint:
    - Must be finite and strictly positive.

    6. INITIAL TIMESTEP (t)
    The timestep used to begin the numerical integration.

    Unit: seconds (s)

    Constraint:
    - Must be finite and strictly positive.

    7. MINIMUM TIMESTEP (t_min)
    The smallest timestep permitted during the simulation.

    Unit: seconds (s)

    Constraints:
    - Must be finite and strictly positive.
    - Must be strictly smaller than the initial timestep.

    8. MAXIMUM TIMESTEP (t_max)
    The largest timestep permitted during the simulation.

    Unit: seconds (s)

    Constraint:
    - Must be finite.
    - Must be strictly greater than the initial timestep.

    IMPORTANT INPUT RULES

    - All numerical inputs must be finite.
    - NaN and infinite values are not accepted.
    - Inputs must be numerical; non-numerical entries are
    rejected.
    - All quantities must be supplied using the specified
    SI units.
    - Invalid inputs must be corrected before the simulation
    can proceed.

    ============================================================
                    BEFORE YOU BEGIN
    ============================================================

    Please ensure that your initial conditions and simulation
    settings are physically meaningful and use consistent SI
    units.

    The quality of a numerical simulation depends not only
    on the integration method, but also on the initial
    conditions and the numerical settings supplied.

    Thank you for using the 3D Newtonian Three-Body
    Gravitational Simulator!

    ============================================================
    """

    print(info)

    # Collect positive masses and physical radii for all three bodies.
    # Repeat the entire set if any body fails the Schwarzschild check.
    while True:
        m_1 = numerical_input(
            "Mass of Body 1",
            "Enter mass of Body 1- ",
            lambda value: value > 0,
            "Mass is to be positive!"
        )

        m_2 = numerical_input(
            "Mass of Body 2",
            "Enter mass of Body 2- ",
            lambda value: value > 0,
            "Mass is to be positive!"
        )

        m_3 = numerical_input(
            "Mass of Body 3",
            "Enter mass of Body 3- ",
            lambda value: value > 0,
            "Mass is to be positive!"
        )

        R_1 = numerical_input(
            "Radius of Body 1",
            "Enter radius of Body 1- ",
            lambda value: value > 0,
            "Radius is to be positive!"
        )

        R_2 = numerical_input(
            "Radius of Body 2",
            "Enter radius of Body 2- ",
            lambda value: value > 0,
            "Radius is to be positive!"
        )

        R_3 = numerical_input(
            "Radius of Body 3",
            "Enter radius of Body 3- ",
            lambda value: value > 0,
            "Radius is to be positive!"
        )

        # Check whether any body lies within its Schwarzschild radius.
        schwarzschild_check_1 = schwarzschild_check(m_1, R_1)
        schwarzschild_check_2 = schwarzschild_check(m_2, R_2)
        schwarzschild_check_3 = schwarzschild_check(m_3, R_3)

        schwarzschild_body_check = (
            schwarzschild_check_1
            or schwarzschild_check_2
            or schwarzschild_check_3
        )

        if not schwarzschild_body_check:
            break

        print(
            "Black Hole Detected! Newtonian gravity can't handle "
            "these cosmic monsters. Please re-enter the mass "
            "or physical radius."
        )

    vectors = dict()

    # Collect all three Cartesian components for each body's initial state.
    for vector_type in ['position', 'velocity']:
        for body_index in [1, 2, 3]:
            print(
                f"Please enter the coordinates for the {vector_type} "
                f"vector of body {body_index}"
            )

            coordinates = list()

            for coordinate_axis in ['x', 'y', 'z']:
                coordinate = numerical_input(
                    (
                        f"{coordinate_axis} coordinate of {vector_type} "
                        f"vector of body {body_index}"
                    ),
                    f"Enter {coordinate_axis} coordinate- "
                )
                coordinates.append(coordinate)

            vectors[f'{vector_type}_{body_index}'] = Vector(*coordinates)

    T = numerical_input(
        "Total runtime",
        "Enter total runtime- ",
        lambda value: value > 0,
        "Total time is to be positive!"
    )

    t = numerical_input(
        "Initial Timestep",
        "Enter initial timestep you wish to start with- ",
        lambda value: value > 0,
        "Initial timestep is to be positive!"
    )

    # Ensure the minimum timestep is positive and smaller than the initial
    # timestep, and that the maximum timestep is larger than the initial one.
    t_min = numerical_input(
        "Minimum Timestep",
        "Enter minimum possible timestep- ",
        lambda value: 0 < value < t,
        "Minimum timestep must be positive and smaller than the initial timestep!"
    )

    t_max = numerical_input(
        "Maximum Timestep",
        "Enter maximum possible timestep- ",
        lambda value: value > t,
        "Maximum timestep must be larger than the initial timestep!"
    )

    result = simulation_controller(
        m_1, m_2, m_3,
        R_1, R_2, R_3,
        vectors['position_1'],
        vectors['position_2'],
        vectors['position_3'],
        vectors['velocity_1'],
        vectors['velocity_2'],
        vectors['velocity_3'],
        T, t, t_min, t_max
    )

    result_display(result)

    history = result['History']

    timesteps = [
        entry['Timestep']
        for entry in history[1:]
        if 'Timestep' in entry
    ]

    if timesteps:
        print("\nTIMESTEP ANALYSIS")
        print("-----------------")
        print(f"Status: {result['Status']}")
        print(f"Termination time: {result['Termination Time']:.6e} s")
        print(f"Accepted steps: {len(timesteps)}")
        print(f"Minimum timestep: {min(timesteps):.6e} s")
        print(f"Maximum timestep: {max(timesteps):.6e} s")
        print(f"Mean timestep: {sum(timesteps) / len(timesteps):.6e} s")
        print(f"First timestep: {timesteps[0]:.6e} s")
        print(f"Last timestep: {timesteps[-1]:.6e} s")
    else:
        print("No timestep data found.")


if __name__ == "__main__":
    newtonian_3d_3_body_simulator()
