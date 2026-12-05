import astropy.constants as const
from math import pi
import numpy as np
from numpy.polynomial.legendre import leggauss
from pathlib import Path
import importlib.util
from inspect import signature
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
from astropy import units as u
import os
from tdpy.angles import unit_circle_ordinate
from tdpy.numerics import weighted_quantile as _weighted_quantile
from tdpy.statistics import finite_pair_mask, maxwellian_component_dispersion, sum_of_products, sum_of_squares
from tdpy.dynamics import pericenter_distance, speed_from_gravitational_parameter
from tdpy.exoplanet import inclination_from_cosine, orbital_period_from_gravitational_parameter, retr_radihill, semimajor_axis_from_gravitational_parameter

from tdpy.numerics import quadrature_pair, quadrature_sum
from tdpy.quadrature import quadrature_components

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
G = const.G.value  # [m^3 kg^-1 s^-2]
G_UNITS = const.G  # [m^3 kg^-1 s^-2]
_G_KPC3_PER_MSUN_YR2 = const.G.to(u.kpc**3 / (u.M_sun * u.yr**2))  # [kpc^3 / (M_sun yr^2)]
_MILKY_WAY_BULGE_MASS_SOLAR = 1.55e10  # [M_sun], Bland-Hawthorn 2016
_MILKY_WAY_BULGE_SCALE_RADIUS_KPC = 0.70  # [kpc]

def schwarzchild_radius(mass, *, gravitational_constant=None):
    """Calculate the Schwarzschild radius for a given mass.

    Parameters
    ----------
    mass : float
        Mass (kg).
    gravitational_constant : float, optional
        Gravitational constant in m^3 kg^-1 s^-2. Defaults to the module value.

    Returns
    -------
    float
        Schwarzschild radius (m).
    """ # Gravitational constant in m^3 kg^-1 s^-2

    if gravitational_constant is None:
        gravitational_constant = G  # [m^3 kg^-1 s^-2]
    return 2 * gravitational_constant * mass / const.c.value**2

def semimajor_axis(period, mass1, mass2):
    """Calculate the semi-major axis of a binary system.

    Parameters
    ----------
    period : float
        Orbital period (s).
    mass1, mass2 : float
        Masses of the two bodies (kg).

    Returns
    -------
    float
        Semi-major axis (m).
    """
    return semimajor_axis_from_gravitational_parameter(
        G * (mass1 + mass2), period, period_divisor_first=True
    )

def orbital_period(semimajor_axis, mass1, mass2):
    """Calculate the orbital period of a binary system.

    Parameters
    ----------
    semimajor_axis : float
        Semi-major axis (m).
    mass1, mass2 : float
        Masses of the two bodies (kg).

    Returns
    -------
    float
        Orbital period (s).
    """
    return orbital_period_from_gravitational_parameter(
        semimajor_axis, G * (mass1 + mass2), factor_outside_root=True
    )

def hill_radius(semimajor_axis, mass1, mass2, eccentricity=0):
    """Calculate the Hill radius of a body in a binary system.

    Parameters
    ----------
    semimajor_axis : float
        Orbital semi-major axis (m).
    mass1, mass2 : float
        Primary and secondary masses (kg).
    eccentricity : float, default=0
        Orbital eccentricity.

    Returns
    -------
    float
        Hill radius (m).
    """
    return retr_radihill(pericenter_distance(semimajor_axis, eccentricity), mass2, mass1 + mass2, preserve_input=True)

def collision_cross_section(rB, v_escB, v1prime):
    """Calculate the collision cross-section.

    Parameters
    ----------
    rB : float
        Radius of body B (m).
    v_escB : float
        Escape speed from body B (m/s).
    v1prime : float
        Incoming speed in body B's frame (m/s).

    Returns
    -------
    float
        Collision cross-section (m^2).
    """
    return area_of_circle(rB) * (1 + (v_escB / v1prime)**2)

def area_of_circle(radius):
    """Calculate the area of a circle given its radius.

    Parameters
    ----------
    radius : float
        Circle radius.

    Returns
    -------
    float
        Circle area.
    """
    return pi * radius**2

def potential_energy(muA, rAB, muB, rClose):
    """Return the specific gravitational potential for two separations.

    Parameters
    ----------
    muA : float
        Standard gravitational parameter for the first pair (m^3/s^2).
    rAB : float
        Separation for the first pair (m).
    muB : float
        Standard gravitational parameter for the second pair (m^3/s^2).
    rClose : float
        Separation for the second pair (m).

    Returns
    -------
    float
        Specific potential (m^2/s^2).
    """
    return -(muA / rAB) - (muB / rClose)

def sigma_cap(v1Mag, v1primeMag, vBMag, v_esc, muB):
    """Return the capture cross-section for the supplied encounter speeds.

    Parameters
    ----------
    v1Mag : float
        Incoming speed (m/s).
    v1primeMag : float
        Incoming speed in body B's frame (m/s).
    vBMag : float
        Orbital speed of body B (m/s).
    v_esc : float
        Escape speed used by the capture model (m/s).
    muB : float
        Gravitational parameter associated with body B (m^3/s^2).

    Returns
    -------
    float
        Capture cross-section (m^2).
    """
    numerator = np.pi * muB**2 * ((v1primeMag**2 - vBMag**2)**2 - v_esc**4)
    denominator = (v1Mag**2 - v_esc**2)**2 * v1primeMag**4
    return numerator / denominator

# def sigma_cap_dEps(v1, v1_prime, vB, v_esc, muB, kappa):
#     """
#     Differential capture cross-section dσ_cap/dε.

#     Parameters
#     ----------
#     v1 : float
#         Incoming velocity.
#     v1_prime : float
#         Incoming velocity in Body B frame.
#     vB : float
#         Orbital velocity of body B.
#     vesc : float
#         Escape velocity of body A or system.
#     muB : float
#         Reduced mass associated with body B (μ_B).
#     kappa : float
#         Energy dissipation parameter.

#     Returns
#     -------
#     float
#         dσ_cap/dε
#     """
#     sigma_cap_val = 16
#     return sigma_cap_val / kappa

def sigma_collision(R, b, bmin, rmin):
    """Evaluate the geometric collision-area expression from length inputs.

    Parameters
    ----------
    R, b, bmin, rmin : float
        Lengths expressed in a common unit.

    Returns
    -------
    float
        Cross-sectional area in the square of that unit.
    """
    sigma_int_1 = -(0.5*(-b + R + bmin) * (b + R - bmin) * (b - R + bmin) * (b + R + bmin))**0.5  # [input length^2]
    sigma_int_2 = R**2 * np.arccos((b**2 + R**2 - bmin**2) / (2*b*R))  # [input length^2]
    sigma_int_3 = rmin**2 * np.arccos((b**2 + bmin**2 - R**2) / (2*b*bmin))  # [input length^2]

    return sigma_int_1 + sigma_int_2 + sigma_int_3
    

def crossec_circle_R_b(v1Mag,  vBMag, vBVec, v1primeMag, v1primeVec, vesc, muB):
    v1_prime_vec_xy = v1primeVec.copy()  # [m/s]
    v1_prime_vec_xy[2] = 0.0  # [m/s]
    v1_prime_mag_xy = np.linalg.norm(v1_prime_vec_xy)  # [m/s]

    # Per-element dot product and cross product
    dot_vB_v1p = np.einsum('i... , i... -> ...', vBVec, v1primeVec)  # [m^2/s^2]
    cross_v1p_vB = np.cross(v1primeVec, vBVec)  # [m^2/s^2]

    v1prime_z = v1primeVec[2]  # [m/s]
    v1prime_y = v1primeVec[1]  # [m/s]
    cross_z = cross_v1p_vB[2]  # [m^2/s^2]

    # Build g1..g5 as arrays
    g1 = 4*muB * dot_vB_v1p * (v1primeMag**6) * v1prime_z  # [m^12/s^11]
    g2 = 4*(muB**3) * dot_vB_v1p * (v1primeMag**2) * v1prime_z  # [m^14/s^11]
    g3 = 4*muB * (v1primeMag**7) * cross_z  # [m^12/s^11]
    g4 = np.sign(v1prime_y) * (v1_prime_mag_xy**8) * v1_prime_mag_xy * (v1Mag**2 - vesc**2)  # [m^11/s^11]
    g5 = 2 * np.sign(v1prime_y) * (muB**2) * (v1primeMag**4) * v1_prime_mag_xy * (v1primeMag**2 + vBMag**2 - vesc**2)  # [m^13/s^11]

    # Avoid divisions by zero and negative expr with masks
    mask = (g1 != 0) & (g4 != 0)
    expr = np.zeros_like(g1)  # [m^2]
    expr[mask] = g2[mask]/g1[mask] + (g1[mask]**2 + g3[mask]**2)/(4*g4[mask]**2) - g5[mask]/g4[mask]  # [m^2]

    # Only keep positive expr
    pos = mask & (expr > 0)

    Rb = np.zeros_like(expr)  # [m]
    b = np.zeros_like(expr)  # [m]

    Rb[pos] = np.sqrt(expr[pos])
    b[pos] = -0.5*(g3[pos] + g1[pos]) / g4[pos]  # [m]

    return Rb, b
    
def reduced_mass(mass1, mass2, approx=False):
    """
    Reduced mass μ.

    Parameters
    ----------
    mass1 : float
        Mass of body 1.
    mass2 : float
        Mass of body 2.
    approx : bool
        If True, use approximation for mass1 >> mass2.

    Returns
    -------
    float
        Reduced mass μ.
    """
    if approx:
        return mass2
    else:
        return (mass1 * mass2) / (mass1 + mass2)
    
def standard_gravitational_parameter(mass1, mass2, approx=False):
    """
    Standard gravitational parameter μ.

    Parameters
    ----------
    mass1 : float
        Mass of body 1.
    mass2 : float
        Mass of body 2.
    approx : bool
        If True, use approximation for mass1 >> mass2.

    Returns
    -------
    float
        Standard gravitational parameter μ.
    """
    if approx:
        return G * mass1
    else:
        return G * (mass1 + mass2)

def v_esc(muA, rAB):
    """Return escape speed at separation rAB.

    Parameters
    ----------
    muA : float
        Standard gravitational parameter (m^3/s^2).
    rAB : float
        Separation between bodies A and B (m).

    Returns
    -------
    float
        Escape speed (m/s).
    """

    return speed_from_gravitational_parameter(2 * muA, rAB)


def r_close(epsilon, muA, muB, rAB, approx=False):
    """Return the close-approach distance under the selected approximation.

    Parameters
    ----------
    epsilon : float
        Dimensionless energy-dissipation parameter.
    muA : float
        Standard gravitational parameter for the first pair (m^3/s^2).
    muB : float
        Standard gravitational parameter for the second pair (m^3/s^2).
    rAB : float
        Initial separation (m).
    approx : bool
        Whether to use the approximate expression.

    Returns
    -------
    float
        Close-approach distance (m).
    """
    if approx:
        return rAB * (epsilon * muB / muA)**(1/3)
    else:
        return rAB * (epsilon * muB / (2 * muA))**(1/3)

def r_min(muB, b, v1_prime):
    """Return closest-approach distance for the incoming trajectory.

    Parameters
    ----------
    muB : float
        Standard gravitational parameter for body B (m^3/s^2).
    b : float
        Impact parameter (m).
    v1_prime : float
        Incoming speed in body B's frame (m/s).

    Returns
    -------
    float
        Closest-approach distance (m).
    """

    r_min = (np.sqrt(muB**2 + b**2 * v1_prime**4) - muB) / (v1_prime**2)  # [m]

    return r_min

def r_AB_vec(rAB, lambda_1):
    """
    Separation vector between bodies A and B r_AB.

    Parameters
    ----------
    rAB : float
        Separation between bodies A and B.
    lambda_1 : float
        Orbital phase angle of Body B (0 to 2π).

    Returns
    -------
    array
        Position vector of Body B relative to Star A: [x, y, z]
    """
    rABVec =rAB* np.array([ # broadcast over grid
        np.sin(lambda_1),
        -np.cos(lambda_1),
        np.zeros_like(lambda_1)
    ])
    return rABVec

def b_min(muB, rB, v1_prime):
    """Return the grazing impact-parameter threshold for body B.

    Parameters
    ----------
    muB : float
        Standard gravitational parameter for body B (m^3/s^2).
    rB : float
        Radius of body B (m).
    v1_prime : float
        Incoming speed in body B's frame (m/s).

    Returns
    -------
    float
        Impact parameter (m).
    """
    b_min = np.sqrt(2*muB*rB + (rB*v1_prime)**2) / v1_prime  # [m]

    return b_min

def v_1_mag(v_inf, muA, muB, rAB, rClose):
    """Return incoming speed at the encounter.

    Parameters
    ----------
    v_inf : float
        Incoming speed at infinity (m/s).
    muA : float
        Standard gravitational parameter for the first pair (m^3/s^2).
    muB : float
        Standard gravitational parameter for the second pair (m^3/s^2).
    rAB : float
        Separation for the first pair (m).
    rClose : float
        Close-approach distance for the second pair (m).

    Returns
    -------
    float
        Incoming speed at the encounter (m/s).
    """

    term1 = v_inf**2 + (2 * muA / rAB)
    term2 = (2 * muB / rClose)
    return np.sqrt(term1 + term2)

def v_1_vec(v1Mag, beta_1):
    """Return the incoming velocity vector.

    Parameters
    ----------
    v1Mag : float
        Incoming speed (m/s).
    beta_1 : float
        Out-of-plane angle (radians).
    
    Returns
    -------
    numpy.ndarray
        Incoming velocity vector (m/s).
    """
    # v1 direction set by (β1, λ1) as in Lehmann fig. 2
    v1_vec = v1Mag * np.array([
        np.zeros_like(beta_1),
        -np.cos(beta_1),
        np.sin(beta_1),
    ])  # [m/s]
    return v1_vec

def v_1_prime_mag(v1primeVec):
    """Return the incoming speed in body B's frame.

    Parameters
    ----------
    v1primeVec : numpy.ndarray
        Incoming velocity vector in body B's frame (m/s).
    Returns
    -------
    float
        Speed in body B's frame (m/s).
    """
    return np.linalg.norm(v1primeVec)

def v_1_prime_vec(v1Vec, vBVec):
    """Return the incoming velocity relative to body B.

    Parameters
    ----------
    v1Vec : numpy.ndarray
        Incoming velocity in the system frame (m/s).
    vBVec : numpy.ndarray
        Orbital velocity of body B (m/s).
    Returns
    -------
    numpy.ndarray
        Incoming velocity in body B's frame (m/s).
    """
    v1_prime_vec = v1Vec - vBVec  # [m/s]
    return v1_prime_vec

def v_2_prime_vec(v1primeVec, v1primeMag, muB, b, phi):
    """Return the outgoing velocity in body B's frame after scattering.

    Parameters
    ----------
    v1primeVec : numpy.ndarray
        Incoming velocity vector in body B's frame (m/s).
    v1primeMag : float
        Incoming speed in body B's frame (m/s).
    muB : float
        Gravitational parameter associated with body B (m^3/s^2).
    b : float
        Impact parameter (m).
    phi : float
        Impact-parameter angle (radians).
    Returns
    -------
    numpy.ndarray
        Outgoing velocity in body B's frame (m/s).
    """

    cosPsi = cos_psi(muB, b, v1primeMag)
    sinPsi = sin_psi(cosPsi)
    b_hat = b_unit_vector(v1primeMag=v1primeMag, v1primeVec=v1primeVec, phi=phi)  # dimensionless impact direction
    # q = np.sqrt(1 + v1prime_z**2/v1primeMag_xy**2)
    # q = 1/(v1primeMag_xy * v1primeMag)

    term1 = cosPsi * v1primeVec
    term2 = -sinPsi * v1primeMag * b_hat

    # term2 = ((2 * np.sign(v1prime_y) * muB * v1primeMag * b)/(b**2 * v1primeMag**4 + muB**2)) * np.array([
    #     q * (- v1prime_x * v1prime_z * np.sin(phi) + v1primeMag * v1prime_y * np.cos(phi)),
    #     q * (v1prime_y * v1prime_z * np.sin(phi) + v1primeMag * v1prime_x * np.cos(phi)),
    #     q * (v1primeMag_xy**2 * np.sin(phi))
    # ])
    # term2 = ((2 * np.sign(v1prime_y) * muB * v1primeMag * b)/(b**2 * v1primeMag**4 + muB**2)) * np.array([
    #     q * (v1prime_x * v1prime_z * np.sin(phi) - v1primeMag * v1prime_y * np.cos(phi)),
    #     q * (v1prime_y * v1prime_z * np.sin(phi) + v1primeMag * v1prime_x * np.cos(phi)),
    #     -v1primeMag*v1primeMag_xy * np.sin(phi)
    # ])
    # term2 = ((2  * muB * v1primeMag**2 * b)/(b**2 * v1primeMag**4 + muB**2)) * np.array([
    #     q * (- v1prime_x * v1prime_z * np.sin(phi) - v1primeMag * v1prime_y * np.cos(phi)),
    #     q * (- v1prime_y * v1prime_z * np.sin(phi) + v1primeMag * v1prime_x * np.cos(phi)),
    #     q * (v1primeMag_xy**2 * np.sin(phi))
    # ])
    return term1 + term2

def v_2_prime_mag(v2primeVec):
    """Return the outgoing speed in body B's frame.

    Parameters
    ----------
    v2primeVec : numpy.ndarray
        Outgoing velocity vector in body B's frame (m/s).

    Returns
    -------
    float
        Outgoing speed in body B's frame (m/s).
    """
    return np.linalg.norm(v2primeVec)

def v_2_vec(v2primeVec, vBVec):
    """Return the outgoing velocity in the system frame.

    Parameters
    ----------
    v2primeVec : numpy.ndarray
        Outgoing velocity in body B's frame (m/s).
    vBVec : numpy.ndarray
        Orbital velocity of body B (m/s).

    Returns
    -------
    numpy.ndarray
        Outgoing velocity in the system frame (m/s).
    """
    v2_vec = v2primeVec + vBVec  # [m/s]
    return v2_vec

def v_2_mag(v2Vec):
    """
    Magnitude of outgoing velocity |v2|.
    Parameters
    ----------
    v2Vec : numpy.ndarray
        Outgoing velocity vector (m/s).
    Returns
    -------
    float
        Outgoing speed (m/s).
    """
    return np.linalg.norm(v2Vec)

def deflection_angle(cos_psi):

    return np.arccos(np.clip(cos_psi, -1, 1))

def cos_psi(muB, b, v1primeMag):
    """Return the cosine of the deflection angle.

    Parameters
    ----------
    muB : float
        Gravitational parameter associated with body B (m^3/s^2).
    b : float
        Impact parameter (m).
    v1primeMag : float
        Incoming speed in body B's frame (m/s).

    Returns
    -------
    float
        Cosine of the deflection angle.
    """
    return (b**2 * v1primeMag**4 - muB**2)/(b**2 * v1primeMag**4 + muB**2)

def sin_psi(cos_psi):
    """Return the sine of the deflection angle from its cosine.

    Parameters
    ----------
    cos_psi : float or numpy.ndarray
        Cosine of the deflection angle.
    Returns
    -------
    float
        sin(ψ)
    """
    # sinPsi = (2 * b * v1primeMag**2 * muB) / (b**2 * v1primeMag**4 + muB**2)
    # cos_psi = cosPsi(muB, b, v1primeMag)
    sinPsi_alt = unit_circle_ordinate(cos_psi)
    return  sinPsi_alt

def v_B_vec(vBMag, lambda_1):
    """
    Orbital velocity vector of body B vB.
    Parameters
    ----------
    vBMag : float
        Orbital speed of body B (m/s).
    lambda_1 : float
        Orbital phase angle of body B (radians).

    Returns
    -------
    numpy.ndarray
        Orbital velocity vector of body B (m/s), in the orbital plane.
    """
    vBVec = vBMag * np.array([np.cos(lambda_1), np.sin(lambda_1), np.zeros_like(lambda_1)])
    return vBVec

def U(muA, muB, rAB, rClose):
    """Preserve the historical argument order for ``potential_energy``.

    Parameters
    ----------
    muA : float
        Standard gravitational parameter for the first pair (m^3/s^2).
    muB : float
        Standard gravitational parameter for the second pair (m^3/s^2).
    rAB : float
        Separation for the first pair (m).
    rClose : float
        Separation for the second pair (m).

    Returns
    -------
    float
        Specific potential (m^2/s^2).
    """
    return potential_energy(muA, rAB, muB, rClose)

def specific_E2(v2Mag, U):
    """Return the final specific orbital energy.

    Parameters
    ----------
    v2Mag : float
        Outgoing speed (m/s).
    U : float
        Specific gravitational potential (m^2/s^2).

    Returns
    -------
    float
        Specific orbital energy (m^2/s^2).
    """
    return 0.5 * v2Mag**2 + U

def specific_L2(rABVec, v2Vec):
    """Return the magnitude of the final specific angular momentum.

    Parameters
    ----------
    rABVec : float
        Separation vector (m).
    v2Vec : float
        Outgoing velocity vector (m/s).

    Returns
    -------
    float
        Specific angular momentum (m^2/s).
    """
    return np.linalg.norm(np.cross(rABVec, v2Vec))


def a_e(muA, specE2, specL2):
    """Return semi-major axis and eccentricity from orbital energy and momentum.

    Parameters
    ----------
    muA : float
        Standard gravitational parameter (m^3/s^2).
    specE2 : float
        Specific orbital energy (m^2/s^2).
    specL2 : float
        Specific angular momentum (m^2/s).

    Returns
    -------
    float
        Semi-major axis (m) and eccentricity.
    """
    a = - muA / (2*specE2)  # [m]
    e = np.sqrt(1 - (specL2**2) / (muA * a))  # dimensionless
    return a, e

def beta_2(L_vec, vBVec, rABVec):
    """Return the inclination between the outgoing orbit and body B's orbit.

    Parameters
    ----------
    L_vec : numpy.ndarray
        Outgoing specific angular-momentum vector.
    vBVec : numpy.ndarray
        Orbital velocity vector of body B (m/s).
    rABVec : numpy.ndarray
        Separation vector between bodies A and B (m).

    Returns
    -------
    float
        Relative inclination (degrees).
    """
    L_mag = np.linalg.norm(L_vec)  # [m^2/s]
    # Body B's angular momentum (circular orbit in xy-plane)
    L_B = np.cross(rABVec, vBVec)  # [m^2/s]
    L_B_hat = L_B / np.linalg.norm(L_B)  # dimensionless

    # Relative inclination
    cos_rel = np.dot(L_vec, L_B_hat) / L_mag
    rel_inclination_deg = inclination_from_cosine(np.clip(cos_rel, -1, 1), degrees_ufunc=True)  # [deg]
    return rel_inclination_deg

def annular_cross_section(b_min, b_max):
    """Return the area between two impact-parameter radii.

    Parameters
    ----------
    b_min : float
        Inner radius (units of length).
    b_max : float
        Outer radius (units of length).

    Returns
    -------
    float
        Area (units of length squared).
    """
    return np.pi * (b_max**2 - b_min**2)

def capture_cross_section_MC(b, n_sampled):
    """Estimate capture cross-section from sampled impact parameters.

    Parameters
    ----------
    b : array-like
        Sampled impact parameters in meters.
    n_sampled : int
        Number of Monte Carlo samples.

    Returns
    -------
    float
        Estimated cross-section in AU^2.
    """
    b_au = (np.array(b)*u.m).to(u.au)  # [au]
    return 2 * np.pi * (np.max(b_au)-np.min(b_au)) * np.sum(b_au) / n_sampled

def _capture_cross_section_contributions(b_mins, b_maxs):
    """Return trajectory contributions in au^2 from impact parameters in m."""
    b_mins_au = (np.asarray(b_mins) * u.m).to(u.au)  # [au]
    b_maxs_au = (np.asarray(b_maxs) * u.m).to(u.au)  # [au]
    return annular_cross_section(b_mins_au, b_maxs_au)


def capture_cross_section(b_mins, b_maxs, n_sampled):
    """Estimate capture area from sampled impact-parameter bounds.

    Parameters
    ----------
    b_mins : array-like
        Lower impact-parameter bounds for the samples (m).
    b_maxs : array-like
        Upper impact-parameter bounds for the samples (m).
    n_sampled : int
        Number of sampled trajectories.

    Returns
    -------
    tuple
        Per-sample area contributions and their mean, in AU^2.
    """
    contrib = _capture_cross_section_contributions(b_mins, b_maxs)  # [au^2]

    sigma_cap = np.sum(contrib) / n_sampled  # [au^2]

    return contrib / n_sampled, sigma_cap
def b_unit_vector( v1primeMag, v1primeVec, phi):
    """
    v1prime_vec: 3D numpy array (v1x', v1y', v1z')
    phi: scattering plane angle
    """
    v1prime_vec = v1primeVec.copy()  # [m/s]
    v1prime_x = v1prime_vec[0]  # [m/s]
    v1prime_y = v1prime_vec[1]  # [m/s]
    v1prime_z = v1prime_vec[2]  # [m/s]
    v1prime_xy = v1prime_vec.copy()  # [m/s]
    v1prime_xy[2] = 0.0  # [m/s]
    v1primeMag_xy = np.linalg.norm(v1prime_xy)  # [m/s]

    q = 1/(v1primeMag_xy * v1primeMag)  # [s^2/m^2]

    bVec = q * np.array([
        (- v1prime_x * v1prime_z * np.sin(phi) - v1primeMag * v1prime_y * np.cos(phi)),
        (- v1prime_y * v1prime_z * np.sin(phi) + v1primeMag * v1prime_x * np.cos(phi)),
        (v1primeMag_xy**2 * np.sin(phi))
    ])  # dimensionless
    # term2 = ((2 * np.sign(v1prime_y) * muB * v1primeMag * b)/(b**2 * v1primeMag**4 + muB**2)) * np.array([
    #     q * (- v1prime_y * v1prime_z * np.cos(phi) + v1primeMag * v1prime_x * np.sin(phi)),
    #     q * (v1prime_x * v1prime_z * np.cos(phi) + v1primeMag * v1prime_y * np.sin(phi)),
    #     q * (v1primeMag_xy**2 * np.(phi))
    # ])
    return bVec

def integrate_trapezoidal(x, y, max=None, min=None):
    """
    Perform trapezoidal integration.

    Parameters
    ----------
    x : array-like
        Independent variable values.
    y : array-like
        Dependent variable values.

    Returns
    -------
    float
        Integral of y with respect to x.
    """
    if max is not None:
        mask = (np.asarray(x) <= max)
        x = np.asarray(x)[mask]
        y = np.asarray(y)[mask]
    if min is not None:
        mask = (np.asarray(x) >= min)
        x = np.asarray(x)[mask]
        y = np.asarray(y)[mask]
    else:
        x = np.asarray(x)
        y = np.asarray(y)
    integral = np.trapezoid(y, x)  # [x unit * y unit]
    return integral

def gauss_legendre_integral(F, vmin, vmax, n_points=16):
    # Nodes x in [-1, 1], weights w
    x, w = leggauss(n_points)

    # Map nodes to [vmin, vmax]
    v = 0.5 * (vmax - vmin) * x + 0.5 * (vmax + vmin)  # [same unit as vmin/vmax]

    # Evaluate integrand at these v
    F_vals = F(v)  # [same unit as F output]

    # Jacobian factor dv/dx = (vmax - vmin)/2
    return 0.5 * (vmax - vmin) * sum_of_products(w, F_vals)  # [v unit * F unit]

def dict_to_sorted_arrays(occ, key1, key2):
    """Return 1D arrays of the requested fields, sorted by key1 and filtered to positive key2 values."""
    pairs = [
        (d[key1], d[key2])
        for d in occ.values()
        if d[key2] > 0
    ]
    pairs.sort(key=lambda x: x[0])
    v_arr = np.array([p[0] for p in pairs])  # [same unit as key1]
    F_arr = np.array([p[1] for p in pairs])  # [same unit as key2]
    return v_arr, F_arr

def integral_from_grid(v_grid, F_grid, vmin, vmax, n_points=None):
    if n_points is None:
        n_points = len(v_grid)

    def F_interp(v):
        return np.interp(v, v_grid, F_grid)

    return gauss_legendre_integral(F_interp, vmin=vmin, vmax=vmax, n_points=n_points)

def integrate_gauss_legendre(x, y, n=100, exclude_zeros=False):
    """Integrate linearly interpolated samples with Gauss-Legendre quadrature.

    Parameters
    ----------
    x : array-like
        Sample positions paired with ``y``. They need not be sorted.
    y : array-like
        Function values at the positions in ``x``.
    n : int, default=100
        Number of quadrature nodes.
    exclude_zeros : bool, default=False
        If true, discard samples whose ``y`` value is zero.

    Returns
    -------
    float
        Approximate integral from the smallest to largest retained position.
        Returns zero when fewer than two finite sample pairs remain.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if exclude_zeros:
        mask = (y != 0)
        x = x[mask]
        y = y[mask]
    mask = finite_pair_mask(x, y)
    x = x[mask]
    y = y[mask]
    if x.size < 2:
        return 0.0
    # Sort by x
    order = np.argsort(x)
    x = x[order]
    y = y[order]

    def interpolate(values):
        return np.interp(values, x, y)

    return gauss_legendre_integral(interpolate, x[0], x[-1], n_points=n)

def equation(b, v1primeVec, v1primeMag, vBVec, muB, phi, potential_energy, rclose):
    # Returns positive when GW loss < KE (no capture)
    # Returns negative when GW loss > KE (capture possible)
    v2primeVec = v_2_prime_vec(v1primeVec, v1primeMag, muB, b, phi)  # [m/s]
    v2Vec = v_2_vec(v2primeVec=v2primeVec, vBVec=vBVec)  # [m/s]
    v2Mag = v_2_mag(v2Vec)  # [m/s]

    E2_val = 0.5 * v2Mag**2 + potential_energy  # [m^2/s^2]
    return E2_val + muB/rclose  # [m^2/s^2]

def compute_b_max(limit_in_m, b_min,
                   v1primeVec, v1primeMag, vBVec, muB, phi,
                   potential_energy, rclose):
    """Find the upper impact-parameter bound from the capture energy condition.

    If the condition is already positive at ``b_min``, return ``b_min``. If it
    never crosses zero before ``limit_in_m``, return zero.
    """
    # Check if capture is possible at b_min
    eq_at_bmin = equation(b_min, v1primeVec, v1primeMag, vBVec, muB, phi, potential_energy, rclose)  # [m^2/s^2]

    if eq_at_bmin > 0:
        # Even at closest approach, GW loss < KE → no capture possible
        return b_min
    
    # Find where equation crosses zero (GW loss = KE)
    b_guess_max = b_min  # [m]
    
    # Expand search until we bracket the root
    while b_guess_max < limit_in_m:
        eq_at_bmax = equation(b_guess_max, v1primeVec, v1primeMag, vBVec, muB, phi, potential_energy, rclose)  # [m^2/s^2]
        # print(f'bmax guess: {b_guess_max}, equation: {eq_at_bmax}')
        if eq_at_bmax >= 0:
            # Found sign change! equation(b_min) < 0, equation(b_max) > 0
            try:
                b_max = brentq(
                    equation,
                    b_min,
                    b_guess_max,
                    args=(v1primeVec, v1primeMag, vBVec, muB, phi, potential_energy, rclose),
                    xtol=1e-5,
                    rtol=1e-5,
                )  # [m]
                # print(f'bmax found: {b_max}')
                return b_max
            except ValueError:
                return 0
        
        # Still negative - need larger b
        b_guess_max *= 1.01  # [m]
        

    
    return 0

def unit(x):
    x = np.asarray(x, dtype=float)  # [same unit as x]
    n = np.linalg.norm(x)  # [same unit as x]
    if n == 0:
        raise ValueError("Zero vector can't be normalized.")
    return x / n  # dimensionless

def rodrigues_rotate(v, k, angle):
    """
    Rotate vector v about unit axis k by 'angle' (radians).
    """
    v = np.asarray(v, float)  # [same unit as v]
    k = unit(k)  # dimensionless
    return Rotation.from_rotvec(k * angle).apply(v)

def exit_point_from_scatter(v1primeMag, v1primeVec, bVec, muB, rClose, b):
    """Return the trajectory's exit position at rClose in body B's frame.

    The path is determined from the incoming velocity and impact parameter.
    """
    a_hyp = -muB / v1primeMag**2  # [m]
    e = np.sqrt(1.0 + (b * v1primeMag**2 / muB)**2)  # dimensionless
    l = a_hyp * (1 - e**2)  # [m]
    s_in = unit(v1primeVec)  # dimensionless
    n_hat = unit(np.cross(bVec, s_in))  # dimensionless orbit normal
    theta = np.arccos(1.0/e)  # [rad]
    # periapsis direction: p_hat is at angle -theta_inf from s_in
    # This is the actual geometrical periapsis direction of the hyperbolic orbit
    p_hat = rodrigues_rotate(s_in, n_hat, -theta)  # dimensionless periapsis direction
    q_hat = np.cross(n_hat, p_hat)  # dimensionless

    theta_entry = np.arccos((l/rClose - 1)/e)  # [rad]
    # entry_at_rclose = rClose * np.cos(-theta_entry) * p_hat + rClose * np.sin(-theta_entry) * q_hat
    exit_at_rclose = rClose * np.cos(theta_entry) * p_hat + rClose * np.sin(theta_entry) * q_hat  # [m]

    # periapsis_pos = rp * p_hat
    # C_pos = (rp + np.abs(a_hyp)) * p_hat

    return exit_at_rclose

def cartesian_to_spherical(x):
    """
    Convert Cartesian coordinates to spherical (r, theta, phi).
    - r: radial distance
    - theta: polar angle (0 at north pole)
    - phi: azimuthal angle in xy-plane from x-axis
    """
    x = np.asarray(x, float)  # [same unit as Cartesian coordinates]
    r = np.linalg.norm(x)  # [same unit as x]
    if r == 0:
        return 0.0, 0.0, 0.0
    theta = np.arccos(x[2] / r)  # [rad]
    phi = np.arctan2(x[1], x[0])  # [rad]
    return r, theta, phi

def _normal_confidence_multiplier(conf):
    if np.isclose(conf, 0.68):
        return 1.0
    if np.isclose(conf, 0.95):
        return 1.96

    from scipy.stats import norm

    return norm.ppf(0.5 + conf / 2)


def capture_cross_section_and_error(
    b_mins, b_maxs, n_sampled, conf=0.95
    ):
    """Estimate capture area and its uncertainty from sampled impact bounds.

    Parameters
    ----------
    b_mins, b_maxs : array-like
        Lower and upper impact-parameter bounds for each sampled trajectory (m).
    n_sampled : int
        Number of sampled trajectories.
    conf : float, default=0.95
        Confidence level for the symmetric normal interval.

    Returns
    -------
    sigma_hat : float
        Mean capture cross-section (au^2).
    se : float
        Standard error of the mean cross-section (au^2).
    ci : tuple of float
        Lower and upper confidence bounds (au^2).
    """
    X_cap = _capture_cross_section_contributions(b_mins, b_maxs).to_value(u.au**2)  # [au^2]

    S1 = np.sum(X_cap)
    S2 = sum_of_squares(X_cap)

    sigma_hat = S1 / n_sampled  # [au^2]

    se = np.sqrt((S2 - S1**2 / n_sampled) / (n_sampled * (n_sampled - 1)))  # [au^2]

    z = _normal_confidence_multiplier(conf)
    ci = (sigma_hat - z * se, sigma_hat + z * se)  # [au^2]

    return sigma_hat, se, ci

def rate_and_error(cap_rate, sigma_hat, sigma_se, conf=0.95):
    """Propagate cross-section uncertainty to capture rates.

    Parameters
    ----------
    cap_rate : array-like
        Capture rates associated with the cross sections.
    sigma_hat : array-like
        Estimated capture cross sections.
    sigma_se : array-like
        Standard errors of the estimated cross sections.
    conf : float, default=0.95
        Confidence level for the symmetric normal interval.

    Returns
    -------
    mean_rate : numpy.ndarray
        Capture rates as an array.
    se : numpy.ndarray
        Rate errors scaled by the rate-to-cross-section ratio.
    ci : tuple of numpy.ndarray
        Lower and upper confidence bounds.
    """
    # v_inf_au_yr = np.asarray(v_inf_au_yr, dtype=float)
    # vdm_au_yr = (220e3*u.m/u.s).to(u.au/u.yr).value
    # f_approx = (np.sqrt(2/np.pi)) * (v_inf_au_yr**2 / (vdm_au_yr**3)) * np.exp(- (v_inf_au_yr)**2/(2*vdm_au_yr**2))
    mean_rate = np.asarray(cap_rate)  # [same unit as cap_rate]
    sigma_hat = np.asarray(sigma_hat)  # [same unit as sigma_hat input]
    Ak = cap_rate / sigma_hat  # Assuming cap_rate is proportional to sigma_hat, we can estimate the proportionality constant Ak
    se = Ak * sigma_se  # [same unit as cap_rate]
    z = _normal_confidence_multiplier(conf)
    ci = (mean_rate - z * se, mean_rate + z * se)  # [same unit as cap_rate]

    return mean_rate, se, ci

def bootstrap_rmst(times, events, tau_max, rng, n_boot=2000):
    """Estimate restricted mean survival time from bootstrap resamples.

    Parameters
    ----------
    times : array-like
        Event or censoring durations, in the same units as ``tau_max``.
    events : array-like
        Event indicators passed to Lifelines.
    tau_max : float
        Upper time limit for the restricted mean.
    rng : numpy.random.Generator
        Generator used to draw bootstrap samples.
    n_boot : int, default=2000
        Number of bootstrap resamples.

    Returns
    -------
    dict
        Bootstrap mean, sample standard deviation, 95% percentile interval, and
        the resampled restricted means.
    """

    from lifelines import KaplanMeierFitter
    from lifelines.utils import restricted_mean_survival_time

    n = len(times)
    rmst_samples = np.empty(n_boot)  # [same unit as tau_max]

    for j in range(n_boot):

        idx = rng.integers(0, n, size=n)

        t_boot = times[idx]
        e_boot = events[idx]

        kmf = KaplanMeierFitter()
        kmf.fit(t_boot, event_observed=e_boot)

        rmst_samples[j] = restricted_mean_survival_time(  # [same unit as tau_max]
            kmf,
            t=tau_max
        )

    return {
        "bootsrap_mean": np.mean(rmst_samples),
        "se": np.std(rmst_samples, ddof=1),
        "ci95": np.quantile(rmst_samples, [0.025, 0.975]),
        "samples": rmst_samples,
    }

def gl_effective_weights(x, n=100, exclude_zeros=False):
    """
    Return effective linear weights alpha_k such that
    integrate_gauss_legendre(x, y, n=n, exclude_zeros=exclude_zeros)
    == sum_k alpha_k * y_k
    for any y, up to numerical precision.
    """
    x = np.asarray(x, dtype=float)
    m = len(x)
    alpha = np.zeros(m)  # [same unit as x]

    for k in range(m):
        e = np.zeros(m)
        e[k] = 1.0
        alpha[k] = integrate_gauss_legendre(x, e, n=n, exclude_zeros=exclude_zeros)

    return alpha

def integrated_rate_and_error(x, rate_per_v, rate_err_per_v, n_gl=100, q_vals=None):
    """Integrate rate values and propagate independent pointwise errors.

    Parameters
    ----------
    x : array-like
        Grid coordinates paired with the rate values.
    rate_per_v : array-like
        Rate values at the grid coordinates.
    rate_err_per_v : array-like
        Standard errors corresponding to ``rate_per_v``.
    n_gl : int, default=100
        Number of Gauss-Legendre nodes used to form the integration weights.
    q_vals : array-like or None, default=None
        Optional quantiles of the rate values, weighted by the integration
        weights.

    Returns
    -------
    total_rate : float
        Integrated rate.
    total_err : float
        Integrated standard error, assuming errors at distinct grid points are
        independent.
    ci68, ci95 : tuple of float
        Symmetric intervals at one and 1.96 standard errors, respectively.
    alpha : numpy.ndarray
        Effective quadrature weights corresponding to ``x``.
    qvals : numpy.ndarray or None
        Requested weighted quantiles, or ``None`` when ``q_vals`` is omitted.
    """
    x = np.asarray(x, dtype=float)  # [caller-defined unit]
    rate_per_v = np.asarray(rate_per_v, dtype=float)  # [caller-defined unit]
    rate_err_per_v = np.asarray(rate_err_per_v, dtype=float)  # [same unit as rate_per_v]

    alpha = gl_effective_weights(x, n=n_gl)

    if q_vals is not None:
        # e.g. 16th, 50th, 84th percentile values of rate_per_v
        qvals = weighted_quantile(rate_per_v, q_vals, weights=alpha)

    total_rate = sum_of_products(alpha, rate_per_v)  # [x unit * rate_per_v unit]
    total_err = quadrature_sum(alpha * rate_err_per_v)  # [same unit as total_rate]

    z68 = _normal_confidence_multiplier(0.68)
    z95 = _normal_confidence_multiplier(0.95)
    ci68 = (total_rate - z68 * total_err, total_rate + z68 * total_err)  # [same unit as total_rate]
    ci95 = (total_rate - z95 * total_err, total_rate + z95 * total_err)  # [same unit as total_rate]

    return total_rate, total_err, ci68, ci95, alpha, qvals if q_vals is not None else None

def weighted_quantile(values, quantiles, weights=None):
    """Compute unweighted quantiles with NumPy.

    With weights, retain finite values with positive finite weights, clip
    quantiles to [0, 1], and pass them to TDpy's weighted-quantile function.
    """
    values_array = np.asarray(values, dtype=float)
    quantile_values = np.asarray(quantiles, dtype=float)

    if weights is None:
        return np.quantile(values_array, quantile_values)

    sample_weights = np.asarray(weights, dtype=float)
    valid = finite_pair_mask(values_array, sample_weights) & (sample_weights > 0)
    return _weighted_quantile(
        values_array[valid], np.clip(quantile_values, 0.0, 1.0),
        sample_weight=sample_weights[valid],
    )
def dm_density_profile_milkyway(r):
    """
    Einasto density profile for the Milky Way.
    

    Parameters
    ----------
    r : float or array-like
        Galactocentric radius in kpc.

    Returns
    -------
    float or array-like
        Density at radius r in units of M_sun/kpc^3.
    """
    r = np.asarray(r, dtype=float) * u.kpc  # [kpc]
    ## From Lim 2025 best fit. local rho = 0.47
    # rho_0 = 23.5 * 1e-2 * u.M_sun / u.pc**3  # Characteristic density
    # h = 3.6 * u.kpc  # Hubble parameter in units of H_0
    # beta = 1.1
    # rho_0 = rho_0.to(u.M_sun / u.kpc**3)
    # density_in_kpc3 = rho_0 / (((r / h)**beta) * (1 + r / h)**(3-beta))
    # density_in_au3 = density_in_kpc3.to(u.M_sun / u.au**3)

    ## Ou et 2024 best fit. einasto profile with local rho = 0.447
    # rho_0 = 0.447 * u.M_sun / u.pc**3  # Characteristic density
    M0 = 0.62 * 1e11 * u.M_sun  # [M_sun] Normalization mass
    rs = 3.86 * u.kpc  # [kpc] Scale radius
    alpha = 0.91 # Einasto shape parameter
    rho = (M0 / (4 * np.pi * rs**3)) * np.exp(-(r / rs)**alpha)  # [M_sun/kpc^3]

    return rho

# def baryonic_density_profile_milkyway(r):
#     """
#     Baryonic density profile for the Milky Way (disk + bulge + dust + gas).
    
#     Includes exponential disk, Hernquist bulge, warm dust, cold dust, HI gas, and H2 gas.

#     Parameters
#     ----------
#     r : float or array-like
#         Galactocentric radius in kpc.

#     Returns
#     -------
#     float or array-like
#         Baryonic density at radius r in units of M_sun/kpc^3.
#     """
    
#     def _double_exponential_density(M0, r, R_d, z,  z_d):
#         """Density for a double exponential disk."""
#         return (M0 / (4 * np.pi * R_d**2 * z_d)) * np.exp(-r / R_d - np.abs(z) / z_d)
    
#     def _hernquist_density(M_bulge, r_b, r):
#         """Density for a Hernquist bulge."""
#         return (M_bulge * r_b) / ((2 * np.pi) * r * (r_b + r)**3)

#     r = np.asarray(r, dtype=float) * u.kpc
    
#     total_density = 0
#     z = 1 * u.kpc
#     # ===== DISK (Exponential) =====
#     M_disc = 3.65e10 * u.M_sun  # Total disk mass
#     R_d = 2.35 * u.kpc  # Scale radius
#     z_d = 0.14 * u.kpc  # Scale height
#     disk_density = _double_exponential_density(M_disc, r, R_d, z=z, z_d=z_d)
    
#     # ===== BULGE (Hernquist profile) =====
#     M_bulge = 1.55e10 * u.M_sun  # Total bulge mass
#     a_bulge = 0.70 * u.kpc  # Scale radius
#     bulge_density = _hernquist_density(M_bulge, a_bulge, r)
    
#     # ===== WARM DUST (Exponential) =====
#     M_warm_dust = 2.20e5 * u.M_sun
#     R_wd = 3.30 * u.kpc
#     z_wd = 0.09 * u.kpc
#     warm_dust_density = _double_exponential_density(M_warm_dust, r, R_wd, z=z, z_d=z_wd)
    
#     # ===== COLD DUST (Exponential) =====
#     M_cold_dust = 7.00e7 * u.M_sun
#     R_cd = 5.00 * u.kpc
#     z_cd = 0.10 * u.kpc
#     cold_dust_density = _double_exponential_density(M_cold_dust, r, R_cd, z=z, z_d=z_cd)
    
#     # ===== HI GAS (Exponential) =====
#     M_HI = 8.20e9 * u.M_sun
#     R_HI = 18.24 * u.kpc
#     z_HI = 0.52 * u.kpc
#     HI_density = _double_exponential_density(M_HI, r, R_HI, z=z, z_d=z_HI)
    
#     # ===== H2 GAS (Exponential) =====
#     M_H2 = 1.30e9 * u.M_sun
#     R_H2 = 2.57 * u.kpc
#     z_H2 = 0.08 * u.kpc
#     HII_density = _double_exponential_density(M_H2, r, R_H2, z=z, z_d=z_H2)
    
#     # total_density = disk_density + bulge_density + warm_dust_density + cold_dust_density + HI_density + HII_density

#     return (disk_density, bulge_density, warm_dust_density, cold_dust_density, HI_density, HII_density)
def _hernquist_density(M_bulge, r_b, r):
    """Density for a Hernquist bulge. Returns M_sun/kpc^3."""
    M_bulge_val = M_bulge.value  # [M_sun]
    r_b_val = r_b.value  # [kpc]
    r_val = r  # [kpc]
    rho = (M_bulge_val * r_b_val) / ((2 * np.pi) * r_val * (r_b_val + r_val)**3)  # [M_sun/kpc^3]
    return rho * u.M_sun / u.kpc**3

def baryonic_mass_and_velocity_milkyway(r, r_in=None, return_components=False):
    """
    Return enclosed baryonic mass and circular speed for the Milky Way.

    Parameters
    ----------
    r : float or array-like
        Galactocentric radius (kpc).
    r_in : float or None, default=None
        Inner radius (kpc) for the enclosed-mass calculation. It does not affect
        the circular-speed calculation.
    return_components : bool, default=False
        If true, also return the enclosed masses of the six modeled components.

    Returns
    -------
    tuple
        Total enclosed baryonic mass (M_sun) and circular speed (km/s). When
        ``return_components`` is true, the tuple also includes the component
        masses in disk, bulge, warm dust, cold dust, HI, and H2 order.
    """
    
    # r = np.asarray(r, dtype=float) * u.kpc
    
    # ===== DISK (Exponential) =====
    M_disc = 3.65e10 * u.M_sun  # [M_sun] Total disk mass
    R_d = 2.35 * u.kpc  # [kpc] Scale radius
    disk_mass = mass_enclosed_disk(r, R_d, M_disc, r_in)  # [M_sun]
    disk_velocity = circular_velocity_disk(r, M_disc, R_d)  # [km/s]
    
    # ===== BULGE (Hernquist profile) =====
    M_bulge = _MILKY_WAY_BULGE_MASS_SOLAR * u.M_sun  # [M_sun]
    a_bulge = _MILKY_WAY_BULGE_SCALE_RADIUS_KPC * u.kpc  # [kpc]
    from functools import partial

    bulge_density_func = partial(_hernquist_density, M_bulge, a_bulge)
    bulge_mass = mass_enclosed_spherical(r, bulge_density_func, r_in)  # [M_sun]
    bulge_velocity = circular_velocity_spherical(r, bulge_density_func)  # [km/s]

    # ===== WARM DUST (Exponential) =====
    M_warm_dust = 2.20e5 * u.M_sun  # [M_sun]
    R_wd = 3.30 * u.kpc  # [kpc]
    warm_dust_mass = mass_enclosed_disk(r, R_wd, M_warm_dust, r_in)  # [M_sun]
    warm_dust_velocity = circular_velocity_disk(r, M_warm_dust, R_wd)  # [km/s]
    
    # ===== COLD DUST (Exponential) =====
    M_cold_dust = 7.00e7 * u.M_sun  # [M_sun]
    R_cd = 5.00 * u.kpc  # [kpc]
    cold_dust_mass = mass_enclosed_disk(r, R_cd, M_cold_dust, r_in)  # [M_sun]
    cold_dust_velocity = circular_velocity_disk(r, M_cold_dust, R_cd)  # [km/s]

    # ===== HI GAS (Exponential) =====
    M_HI = 8.20e9 * u.M_sun  # [M_sun]
    R_HI = 18.24 * u.kpc  # [kpc]
    HI_mass = mass_enclosed_disk(r, R_HI, M_HI, r_in)  # [M_sun]
    HI_velocity = circular_velocity_disk(r, M_HI, R_HI)  # [km/s]

    # ===== H2 GAS (Exponential) =====
    M_H2 = 1.30e9 * u.M_sun  # [M_sun]
    R_H2 = 2.57 * u.kpc  # [kpc]
    H2_mass = mass_enclosed_disk(r, R_H2, M_H2, r_in)  # [M_sun]
    H2_velocity = circular_velocity_disk(r, M_H2, R_H2)  # [km/s]

    # total_density = disk_density + bulge_density + warm_dust_density + cold_dust_density + HI_density + HII_density

    total_mass = disk_mass + bulge_mass + warm_dust_mass + cold_dust_mass + HI_mass + H2_mass  # [M_sun]
    total_velocity = quadrature_components(disk_velocity, bulge_velocity, warm_dust_velocity,
                                           cold_dust_velocity, HI_velocity, H2_velocity)  # [km/s]
    if return_components:
        return total_mass, total_velocity, (disk_mass, bulge_mass, warm_dust_mass, cold_dust_mass, HI_mass, H2_mass)
    return total_mass, total_velocity  

def mass_enclosed_spherical(r, density_profile, r_in=None):
    """
    Mass enclosed within radius r for the Milky Way by integrating the density profile.

    Parameters
    ----------
    r : float or array-like
        Galactocentric radius in kpc (unitless).
    density_profile : callable
        Density function rho(r_val) returning density in M_sun/kpc^3

    Returns
    -------
    float
        Mass enclosed within radius r in units of M_sun.
    """
    if r_in is not None:
        r_in = r_in.value if hasattr(r_in, 'value') else r_in  # [kpc]
        r_array = np.linspace(r_in, r, 1000)  # [kpc]
    else:
        r_array = np.linspace(0.001, r, 1000)  # [kpc]
    rho = density_profile(r_array)  # [M_sun/kpc^3]
    # Ensure rho has proper units
    if not hasattr(rho, 'unit'):
        rho = rho * u.M_sun / u.kpc**3  # [M_sun/kpc^3]
    r_array_kpc = r_array * u.kpc  # [kpc]
    integrand = 4 * np.pi * r_array_kpc**2 * rho  # [M_sun/kpc]
    mass_enclosed = integrate_trapezoidal(r_array, integrand.value) * u.M_sun  # [M_sun]
    return mass_enclosed.value

def circular_velocity_spherical(r, density_profile):
    """
    Circular velocity profile for a spherically symmetric mass distribution.

    Parameters
    ----------
    r : float
        Galactocentric radius in kpc (unitless).
    density_profile : callable
        Density function rho(r_val) returning density in M_sun/kpc^3

    Returns
    -------
    float
        Circular velocity at radius r in km/s (unitless).
    """
    M_enclosed = mass_enclosed_spherical(r, density_profile)  # [M_sun]
    v_sq = _G_KPC3_PER_MSUN_YR2 * (M_enclosed * u.M_sun) / (r * u.kpc)  # [km^2/s^2]
    v_circ = np.sqrt(v_sq).to(u.km / u.s)  # [km/s]
    return v_circ.value

def circular_velocity_disk(R, M, Rd):
    """
    Circular velocity profile for the Milky Way disk component.

    Parameters
    ----------
    R : float
        Galactocentric radius in kpc (unitless).
    M : Quantity
        Disk mass with units (M_sun).
    Rd : Quantity
        Disk scale radius with units (kpc).

    Returns
    -------
    float
        Circular velocity at radius R in km/s.
    """
    from scipy.special import iv, kv
    R_kpc = R * u.kpc  # [kpc]
    y = R_kpc / (2 * Rd)  # dimensionless
    Sigma0 = M / (2 * np.pi * Rd**2)  # [M_sun/kpc^2]
    v_sq = 4 * np.pi * _G_KPC3_PER_MSUN_YR2 * Sigma0 * Rd * y.value**2 * (
        iv(0, y.value) * kv(0, y.value)
        - iv(1, y.value) * kv(1, y.value)
    )  # [kpc^2/yr^2]
    return np.sqrt(v_sq).to(u.km / u.s).value


def mass_enclosed_disk(R, Rd, M, r_in=None):
    """
    Mass enclosed within radius R for the Milky Way disk component.

    Parameters
    ----------
    R : float
        Galactocentric radius in kpc (unitless).
    Rd : Quantity
        Disk scale radius with units (kpc).
    M : Quantity
        Total disk mass with units (M_sun).

    Returns
    -------
    float
        Mass enclosed in M_sun (unitless).
    """
    M_val = M.value  # [M_sun]
    Rd_val = Rd.value  # [kpc]
    if r_in is not None:
        r_in_val = r_in.value if hasattr(r_in, 'value') else r_in  # [kpc]
        M_val_r_in = M_val * (1 - np.exp(-r_in_val / Rd_val) * (1 + r_in_val / Rd_val))  # [M_sun]

        return M_val * (1 - np.exp(-R / Rd_val) * (1 + R / Rd_val)) - M_val_r_in
    else:
        return M_val * (1 - np.exp(-R / Rd_val) * (1 + R / Rd_val))

def dark_matter_mass_and_velocity_milkyway(r):
    """
    Dark matter mass and circular velocity profiles for the Milky Way.

    Parameters
    ----------
    r : float or array-like
        Galactocentric radius in kpc.

    Returns
    -------
    tuple of arrays
        (M_dm, v_dm) where M_dm is the dark matter mass enclosed within radius r in M_sun,
        and v_dm is the circular velocity due to dark matter at radius r in km/s.
    """

    M_dm = mass_enclosed_spherical(r, dm_density_profile_milkyway)  # [M_sun]
    v_dm = circular_velocity_spherical(r, dm_density_profile_milkyway)  # [km/s]
    return M_dm, v_dm

def circular_velocity_milkyway(r):
    """
    Total circular velocity profile for the Milky Way, including both baryonic and dark matter contributions.

    Parameters
    ----------
    r : float or array-like
        Galactocentric radius in kpc.

    Returns
    -------
    float or array-like
        Total circular velocity at radius r in km/s.
    """
    _, v_baryon = baryonic_mass_and_velocity_milkyway(r)  # [km/s]
    _, v_dm = dark_matter_mass_and_velocity_milkyway(r)  # [km/s]
    v_total = quadrature_pair(v_baryon, v_dm)  # [km/s]
    return v_total

# def v_dm_pdf(v, r):
#     """
#     Dark matter velocity distribution function at radius r.

#     Parameters
#     ----------
#     v : float or array-like
#         Velocity in km/s.
#     r : float or array-like
#         Galactocentric radius in kpc.

#     Returns
#     -------
#     float or array-like
#         Probability density of dark matter particles having velocity v at radius r.
#     """
#     v = np.asarray(v, dtype=float) * u.km / u.s
#     r = np.asarray(r, dtype=float) * u.kpc

#     v_circ = circular_velocity_milkyway(r)
#     sigma_v = v_circ / np.sqrt(2)  # Velocity dispersion for isotropic Maxwellian

#     # Maxwell-Boltzmann distribution (truncated at escape velocity)
#     f_v = (v**2 * np.exp(-v**2 / (2 * sigma_v**2))) / (sigma_v**3 * np.sqrt(2 * np.pi))
    
    # return f_v.to(1/(u.km/u.s)).value

def _maxwell_speed_pdf(speed, dispersion):
    return (np.sqrt(2/np.pi)) * (speed**2 / (dispersion**3)) * np.exp(- (speed)**2/(2*dispersion**2))

def _pbh_speed_pdf(v_pbh, r, v_dm, *, old):
    v_inf_au_yr = (v_pbh*(u.km/u.s)).to(u.au/u.yr)  # [au/yr]
    if v_dm is not None:
        v_dm_au_yr = v_dm  # [au/yr]
    else:
        v_dm_au_yr = circular_velocity_milkyway(r) * (u.km/u.s)  # [km/s]
        if not old:
            v_dm_au_yr = v_dm_au_yr.to(u.au / u.yr)  # [au/yr]
    if old:
        sigma_dm_au_yr = v_dm_au_yr.to(u.au / u.yr)  # [au/yr]
    else:
        sigma_dm_au_yr = maxwellian_component_dispersion(v_dm_au_yr)  # [au/yr]
    return _maxwell_speed_pdf(v_inf_au_yr, sigma_dm_au_yr)

def v_pbh_pdf(v_pbh, r, v_dm=None):
    """
    Local dark matter velocity distribution function at the Sun's position.

    Parameters
    ----------
    v : float or array-like
        Velocity in km/s with units.

    Returns
    -------
    float or array-like
        Probability density of dark matter particles having velocity v at the Sun's position.
    """
    return _pbh_speed_pdf(v_pbh, r, v_dm, old=False)

def v_pbh_pdf_old(v_pbh, r, v_dm=None):
    """
    Local dark matter velocity distribution function at the Sun's position.

    Parameters
    ----------
    v : float or array-like
        Velocity in km/s with units.

    Returns
    -------
    float or array-like
        Probability density of dark matter particles having velocity v at the Sun's position.
    """
    return _pbh_speed_pdf(v_pbh, r, v_dm, old=True)

def get_Neq_at_r_f(Mpbh, Neq, ri=None, rf=8, num_points=100):  # [kpc] ri and rf
    """
    Compute total Neq across all v bins for a range of PBH fractions.
    Returns a dict of PBH fraction to total Neq.
    """
    # if pbh_fractions is None:
    #     pbh_fractions = [1e-2, 1e-1, 1.0]
    
    # used_bounds_mode = False
    # if isinstance(pbh_fractions, str) and pbh_fractions == 'bounds':
    bound_ids = ['EGRB', '511keV-DeLaTorreLuque2024', 'CMBevap', 'EDGESevap-Mittal2021',
    'Voyager', 'INTEGRAL', 'LeoTevap', 'SuperK', 'Comptel', 'AMS', 'Xrayevap',
    'LyaEvap-Khan2025', 'OGLE-strict', 'OGLE-highcadence', 'SNe', 'M', 'HSC',
    'EROS', 'Icarus', 'Microlensing-LongDuration', 'Quasars-Xray',
    'FRB-Leung2022', 'Radio', 'CMB', 'EDGES', 'X-ray', 'LeoT', 'WideBinaries',
    'UFdwarfs', 'LIGO', 'LIGO-SGWB-O2', 'LIGO-SGWB-O3', 'LIGO-subsolar',
    'GW-Lensing', 'PBH-EMRIs', '3G-GW-1y', '3G-GW-10y', 'SIGWs', 'OGLE-hint',
    'FL-small', 'GRB-parallax', 'WhiteDwarfmicro', 'Xraylensing-eXTP-proj',
    'GECCO']
    bounds_result = get_pbh_fraction_bounds(Mpbh, bound_id=bound_ids)
    pbh_fractions = [bounds_result['min_fraction'], 1e0]
    # used_bounds_mode = True
    
    total_Neq = Neq  # [au^3]
    total_Neq_kpc3 = (total_Neq * u.au**3).to(u.kpc**3)  # [kpc^3]
    range_kpc3, number_density_in_range_kpc3 = get_pbh_number_density_r(Mpbh, ri=ri, rf=rf, num_points=num_points)  # [kpc], [kpc^-3]
    d = {'total_Neq_kpc3': total_Neq_kpc3.value, 'range_kpc3': range_kpc3, 'number_density_in_range_kpc3': number_density_in_range_kpc3.value}
    
    for i, f in enumerate(pbh_fractions):
        pbh_number_density = number_density_in_range_kpc3 * f  # [kpc^-3]
        neq_range = total_Neq_kpc3 * pbh_number_density  # [dimensionless]
        if i == 0:
            d['Neq_pbh_f_bound'] = neq_range.value
            d['bound_fraction'] = f
        else:
            d['Neq_pbh_f_full'] = neq_range.value
            d['full_fraction'] = f
    return d
    



def get_pbh_number_density_r(Mpbh, ri, rf, num_points, *, density_profile=None):
    """
    Compute PBH number density across a range of radii.
    Return radii [kpc] and number densities [kpc^-3].
    param ri: inner radius in kpc
    param rf: outer radius in kpc
    param num_points: number of points to sample across the radius range
    density_profile: optional callable returning mass density in compatible units
    """
    if ri is not None:
        radii = np.linspace(ri, rf, num_points)  # [kpc]
    else:
        radii = rf  # [kpc]
    if density_profile is None:
        density_profile = dm_density_profile_milkyway
    dm_densities = density_profile(radii)  # [M_sun/kpc^3]
    mpbh = (Mpbh * u.kg).to(u.M_sun)  # [M_sun]
    n_pbh = dm_densities / mpbh  # [kpc^-3]
    return radii, n_pbh


def _load_pbhbounds_tools(pbhbounds_path):
    """Load the tools module from a Captus-compatible PBHbounds checkout."""
    tools_path = Path(pbhbounds_path) / "tools.py"
    if not tools_path.exists():
        raise FileNotFoundError(f"PBHbounds tools.py not found at: {tools_path}")
    spec = importlib.util.spec_from_file_location("pbhbounds_tools", tools_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for {tools_path}")
    tools = importlib.util.module_from_spec(spec)
    print(f"Reading from {tools_path}...")
    spec.loader.exec_module(tools)
    return tools


def get_pbh_fraction_bounds(Mpbh, bound_id, return_all_bounds=False):
    """
    Get the PBH fraction bounds for the mC mass from PlotPBHbounds module.
    
    Parameters
    ----------
    Mpbh : float
        The PBH mass in kg
    bound_id : str or list
        Single bound ID name(s) to query (e.g., 'LIGO', 'Microlensing', etc.)
        See PBHbounds/bounds/ for available bound files.
    return_all_bounds : bool
        If True and bound_id is a list, return all bounds. If False, return minimum.
        
    Returns
    -------
    dict : Contains 'mC_Msun' and bound values 'bound_{bound_id}' for each constraint
    """
    # Get the PBHbounds path from the environment variable
    pbhbounds_path = os.environ.get("PBHBOUNDS_PATH")

    if pbhbounds_path is None:
        raise ValueError(
            "PBHbounds path not provided. Pass pbhbounds_path=... "
            "or set the PBHBOUNDS_PATH environment variable."
        )
    # Load PBHbounds tools module
    tools = _load_pbhbounds_tools(pbhbounds_path)
    
    # Convert mC from kg to solar masses
    mC_kg = Mpbh  # [kg]
    if mC_kg is None:
        raise ValueError("Mpbh must be provided to compute mC and query bounds.")
    return _evaluate_pbh_fraction_bounds(tools, mC_kg, bound_id, return_all_bounds)


def _evaluate_pbh_fraction_bounds(tools, mC_kg, bound_id, return_all_bounds=False, *, warn_on_error=False):
    """Interpolate PBH fractions for a mass in kg, retaining per-bound status."""
    mC_Msun = (mC_kg * u.kg).to(u.M_sun).value  # [M_sun]
    
    # Ensure bound_id is a list
    if isinstance(bound_id, str):
        bound_ids = [bound_id]
    else:
        bound_ids = list(bound_id)
    
    result = {'mC_kg': mC_kg, 'mC_Msun': mC_Msun}
    bounds_values = []
    
    for bid in bound_ids:
        try:
            # Load bound data from PlotPBHbounds
            m_arr, f_arr = tools.load_bound(bid)  # [M_sun], dimensionless
            
            # Interpolate to find f at mC_Msun
            # Handle case where mC is outside the bounds
            if mC_Msun < m_arr.min() or mC_Msun > m_arr.max():
                f_at_mC = np.nan  # Out of range
                status = "out_of_range"
            else:
                # Use log-log interpolation for better accuracy
                f_at_mC = np.interp(np.log10(mC_Msun), np.log10(m_arr), np.log10(f_arr), left=np.nan, right=np.nan)
                f_at_mC = 10**f_at_mC if not np.isnan(f_at_mC) else np.nan
                status = "valid"
            
            result[f'bound_{bid}'] = f_at_mC
            result[f'status_{bid}'] = status
            bounds_values.append(f_at_mC)
            
        except Exception as e:
            if warn_on_error:
                print(f"Warning: Could not load bound '{bid}': {e}")
            result[f'bound_{bid}'] = np.nan
            result[f'status_{bid}'] = "error"
    
    # If multiple bounds and not returning all, compute summary statistics
    if len(bounds_values) > 1 and not return_all_bounds:
        valid_bounds = [b for b in bounds_values if not np.isnan(b)]
        if valid_bounds:
            result['min_fraction'] = np.min(valid_bounds)
            result['max_fraction'] = np.max(valid_bounds)
            result['mean_fraction'] = np.mean(valid_bounds)
    
    return result

def star_number_at_r(r, dr, M_star=1.0, fraction = 1.0, *, mass_and_velocity=None):  # [kpc] r and dr, [M_sun] M_star
    """
    Estimate the number of stars at radius r, given a stellar mass M_star.
    
    Parameters
    ----------
    r : float
        Galactocentric radius in kpc.
    M_star : float
        Average mass of a star in solar masses (default 1.0 M_sun).
    mass_and_velocity : callable, optional
        Baryonic mass and velocity model. Defaults to the current Milky Way model.
        
    Returns
    -------
    N_stars : float
        Estimated number of stars at radius r.
    """

    r_in, r_out = r - dr/2, r + dr/2  # [kpc]
    if r_in < 0:
        r_in = 0.001  # [kpc]
    if mass_and_velocity is None:
        mass_and_velocity = baryonic_mass_and_velocity_milkyway
    M_disk, M_bulge = mass_and_velocity(r_out, r_in, return_components=True)[2][:2]  # [M_sun]
    N_bulge = (M_bulge / M_star) * fraction
    N_disk = (M_disk / M_star) * fraction
    return N_bulge + N_disk

def _local_stellar_count_reference(M_star):
    rho_100 = 0.025  # [M_sun/pc^3], Lutsenko 2025
    r_100 = 100  # [pc]
    M_100 = rho_100 * (4 / 3) * np.pi * r_100**3  # [M_sun]
    return M_100 / M_star, r_100


def star_number_at_ring(r, M_star=1.0, fraction = 1.0):  # [kpc] r, [M_sun] M_star
    """
    Estimate the number of stars in a ring at radius r with width dr, given a stellar mass M_star.
    
    Parameters
    ----------
    r : float
        Galactocentric radius in kpc.
    M_star : float
        Average mass of a star in solar masses (default 1.0 M_sun).
        
    Returns
    -------
    N_stars : float
        Estimated number of stars in the ring at radius r.
    """
    N_100, r_100 = _local_stellar_count_reference(M_star)  # [pc] r_100, dimensionless N_100
    
    # Convert r to pc for density calculation
    ring_at_SN = 2 * np.pi * r * 1000  # [pc] Solar-neighborhood ring circumference
    spheres_in_ring = ring_at_SN / (2 * r_100)  # [dimensionless]
    
    N_stars = N_100 * spheres_in_ring * fraction  # Total number of stars in the ring
    
    return N_stars

def star_number_at_disc(r_in, r_out, M_star=1.0, fraction = 1.0):  # [kpc] r_in and r_out, [M_sun] M_star
    """
    Estimate the number of stars in a disc between radii r_in and r_out, given a stellar mass M_star.
    
    Parameters
    ----------
    r_in : float
        Inner radius of the disc in kpc.
    r_out : float
        Outer radius of the disc in kpc.
    M_star : float
        Average mass of a star in solar masses (default 1.0 M_sun).
        
    Returns
    -------
    N_stars : float
        Estimated number of stars in the disc between r_in and r_out.
    """
    N_100, r_100 = _local_stellar_count_reference(M_star)  # [pc] r_100, dimensionless N_100
    
    # Convert radii to pc for density calculation
    r_in_pc = r_in * 1000  # [pc]
    r_out_pc = r_out * 1000  # [pc]
    
    area_disc = annular_cross_section(r_in_pc, r_out_pc)  # [pc^2]
    N_stars = N_100 * (area_disc / area_of_circle(r_100)) * fraction
    return N_stars

def star_number_galactic_bulge(r, M_star=1.0, fraction = 1.0):  # [kpc] r, [M_sun] M_star
    """
    Estimate the number of stars in the galactic bulge within radius r, given a stellar mass M_star.
    
    Parameters
    ----------
    r : float
        Galactocentric radius in kpc.
    M_star : float
        Average mass of a star in solar masses (default 1.0 M_sun).
        
    Returns
    -------
    N_stars : float
        Estimated number of stars in the galactic bulge within radius r.
    """
    # Bulge density profile (e.g., Hernquist profile)
    # For simplicity, we can use a Hernquist profile: rho(r) = (M_bulge * r_b) / (2 * pi * r * (r_b + r)^3)
    
    M_bulge = _MILKY_WAY_BULGE_MASS_SOLAR  # [M_sun]
    a_bulge = _MILKY_WAY_BULGE_SCALE_RADIUS_KPC  # [kpc]
    
    # Convert r to kpc for density calculation
    r_kpc = r  # [kpc]
    
    # Calculate mass enclosed within radius r using Hernquist profile
    def hernquist_mass_enclosed(radius):
        return M_bulge * (radius**2 / (radius + a_bulge)**2)
    
    M_enclosed = hernquist_mass_enclosed(r_kpc)  # [M_sun]
    N_stars = (M_enclosed / M_star) * fraction  # Number of stars based on enclosed mass and average star mass
    return N_stars

### GW capture calculations

# def galactic_dm_maxwell_dist(v, r=8):
#     if v <= 550:
#         f_vinf = v_pbh_pdf(v, r=r)
#         return f_vinf.value

#     else:
#         f_vinf = 0
#         return f_vinf
    
# def neq_r_f(Mpbh, Neq, ri=None, rf=8):
#     n = get_Neq_at_r_f(Mpbh, Neq, ri=ri, rf=rf, num_points=1)
#     return n

# def coalescence_time_v3(b, M_pbh, M_star, a, e): # Maggiore 2007
#     omega_0 = np.sqrt(G * (M_pbh + M_star) / a**3)
#     T0 = 2 * np.pi / omega_0
#     mu = (M_pbh * M_star) / (M_pbh + M_star)
#     tau0 = (5/256) * (const.c.value**5 * a**4) / (G**3 * mu *(M_pbh + M_star)**2)
#     # R0 = b * np.sqrt(-(e**2 - 1))
#     # T0 = R0 * (2*np.pi)/np.sqrt(G*(M_pbh + M_star))
#     F = (768/425) * (1-e**2)**(7/2)
#     # return ((9.829)*u.Myr).to(u.s).value * ((T0/3600)**(8/3)) * ((const.M_sun.value/(M_pbh + M_star))**2/3) * (const.M_sun.value/mu) * F
#     return tau0 * F

# def coalescence_time_v4(a0, e0, M_pbh, M_star): #Peters 1964

#     beta = (64/5) * (G**3 * M_pbh * M_star * (M_pbh + M_star)) / (const.c.value**5)
#     Tc = a0**4 / (4 * beta)
#     T = (768/425) * Tc * (1-e0**2)**(7/2)
#     # T = (768/425) * (np.pi/v_inf**3) * (M_pbh + M_star) * np.sqrt((b/limit_in_m)**21 / (1 - (b/limit_in_m)**7))
#     return T

# def coalescence_time_v5(v_inf, b, M_pbh, M_star, R_star, E, a0, e0): #Caiozzo et al. 2024

#     v_star = np.sqrt(G * M_star / R_star) / const.c.value
#     v_inf = v_inf / const.c.value
#     T_decay = 3.53 * 10**(-2) * (v_inf * b)**7 * const.c.value**5 / np.sqrt(G**5 * M_pbh * M_star**3 * R_star**7 *v_star**14 * (-2*E))
#     # T_decay = (3/85) * (v_inf * b)**7 * const.c.value**5  / np.sqrt(G**12 * M_pbh * M_star**10  * (-2*E))
#     # F = (768/425) * (1-e0**2)**(7/2)
#     # T_decay = (const.c.value**5/G**6) * (15/(304 * M_pbh * M_star**2)) * ((a0 * (1-e0**2))/1.135)**4 * F
#     return T_decay

# def coalescence_time_v6(v_inf, b, b_max, M_pbh, M_star): #Radial 2025
#     # b_prop = b/b_max
#     # # M_pbh = M_pbh * G / const.c.value**2
#     # # M_star = M_star * G / const.c.value**2
#     Msun = const.M_sun.value 
#     # # v_inf = v_inf / const.c.value
#     # mu = (M_pbh * M_star) / (M_pbh + M_star)
#     # nu = mu / (M_pbh + M_star)
#     # b_max = (19*np.pi*(nu)/3)**(1/7) * (G * (M_pbh + M_star)/v_inf**2) * (const.c.value/v_inf)**(5/7) # * const.G.value**(2/7) * const.c.value**(-5/7)
#     # b = b_prop * b_max
#     T = (1.08*u.day).to(u.s).value * ((M_pbh + M_star)/Msun) * ((v_inf/1e5)**-3) * np.sqrt((b/b_max)**21 / (1 - (b/b_max)**7))
#     M_total = M_pbh + M_star
#     # return (19*np.pi/85) * (G * M_total) / (v_inf**3) * \
#     #        np.sqrt((b/b_max)**21 / (1 - (b/b_max)**7))
#     return T

# def coalescence_time_v7(v_inf, b, b_max, M_pbh, M_star, R_star): #Genolini 2020
#     v_star = np.sqrt(G * M_star / R_star)
#     v_star_in_lightspeed = v_star / const.c.value
#     bc = R_star * np.sqrt(1 + (2  * v_star**2/v_inf**2))
#     T =  16 *(M_pbh/1e19)**(-3/2) * (b/bc)**(21/2) * (v_star_in_lightspeed/0.44)**(-19) * (u.Myr).to(u.s)
#     return T

# def orbital_energy(M_pbh, M_star, v_inf, b, e):
#     mu = (M_pbh * M_star) / (M_pbh + M_star)

#     L, r = orbital_momentum(e, mu, b, v_inf)

#     KE = 0.5 * mu * v_inf**2
#     LE = 0.5 * (L**2) / (mu * r**2)
#     PE = - G * mu * (M_star + M_pbh) / r
#     return KE + PE + LE

# def orbital_momentum(e, mu, b, v_inf):
#     phi = np.arccos(-1/e)
#     R = b * np.sqrt((e**2 - 1))
#     # print('R:', R)
#     r = R / (1 + e * np.cos(phi))
#     if r == np.inf:
#         return 0, r
#     L = mu * b * v_inf
#     print('L:', L, 'r:', r)
#     return L, r

# def r_minimum(M_star, M_pbh, v_inf, e):
#     return G * (M_star + M_pbh) * (e-1) / (v_inf**2)

# def b_minimum(M_star, M_pbh, R_star, v_inf):
#     return np.sqrt(R_star**2 + (2 * G *(M_star + M_pbh) * R_star) / v_inf**2)

# def p_e(e):
#     return ((e + 1)**-3.5) * ((np.arccos(-1/e) * (24 + 73*e**2 + ((37/4)*e**4))) + (602 + 673*e**2) * np.sqrt(e**2 - 1)/12)


# def eccentricity_original(b, M_pbh, M_star, v_inf): # Hyperbolic orbit eccentricity pre GW emission
#     return np.sqrt(1 + (b**2 * v_inf**4) / (G**2 * (M_star + M_pbh)**2))

# def eccentricity_v2(E, L, M_pbh, M_star): # Bound orbit eccentricity post capture
#     mu = (M_pbh * M_star) / (M_pbh + M_star)
#     GM = G * (M_pbh + M_star)
#     val = 1.0 + (2.0 * E * L**2) / (mu**3 * GM**2)
#     # numerical safety
#     return np.sqrt(np.clip(val, 0.0, None))

# def delta_E_GW(e, b, M_pbh, M_star, v_inf):

#     pre_factor = ((8/15)  * (M_pbh**2 * M_star**2)) / ((M_star+ M_pbh)**3 * const.c.value**5)
#     # print('pre factor:', pre_factor)
#     return pre_factor * (p_e(e) / (e - 1)**3.5) * v_inf**7



    