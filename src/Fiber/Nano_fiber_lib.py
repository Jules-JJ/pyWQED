#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 23 15:19:25 2024

This library contains Green's tensors inside and outside the fiber,
with possible parallelization of radiative modes through workers.

@author: juliette
"""

#%% Import libraries

import numpy as np
import cmath
from math import pi, cos, sin, asin, ceil
# import numba
from scipy.special import hankel1
from scipy.special import jvp, h1vp, kvp
from scipy.special import jv, kv
from scipy.integrate import quad_vec
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

#%% Green's tensor in Free space

# @numba.njit()
def _G0(r_vect, r_s, k0):  # -> Matrix (3, 3) with complex values.

    """
    Dimensionless Green's tensor G0/k0.
    ----------
    input :
        
        k0 : wave-vector of light.
        r_vect : position to calculate the field vector in cartesian coordinates.
        r_s : position vector of the source in cartesian coordinates.
    
    output :
        
        G0 : vacuum Green's tensor normalized to have no self-induced shift.
        
    """
    k = k0  # c = 1

    # Cartesian coordinates.
    (x, y, z) = r_vect  # Observation point.
    (xs, ys, zs) = r_s  # Source point.

    # Distance between source and observation points.
    R = np.sqrt((x - xs) ** 2 + (y - ys) ** 2 + (z - zs) ** 2)
    # print(R)

    if R != 0:

        RR = 1 / R ** 2 * np.array([[(x - xs) * (x - xs), (x - xs) * (y - ys), (x - xs) * (z - zs)],
                                    [(y - ys) * (x - xs), (y - ys) * (y - ys), (y - ys) * (z - zs)],
                                    [(z - zs) * (x - xs), (z - zs) * (y - ys), (z - zs) * (z - zs)]])  # Tensor product

        # print("No divergence")
        G0 = np.exp(1j * k * R) / (4 * np.pi * R) * ((1 + (1j * k * R - 1) / ((k * R) ** 2)) * np.identity(3)
                                                     + ((3 - 3j * k * R) / (k * R) ** 2 - 1) * RR)

        # G0 = np.exp(1j*k*R)/(4*np.pi*k*R) * ((1 + (1j*k*R-1)/((k*R)**2))*np.identity(3) \
        # + ((3 - 3j*k*R)/(k*R)**2 - 1) * RR) # Vacuum Green's tensor

    else:

        # print("Divergence")
        # G0 = 1/(3*np.pi*k**2)*np.identity(3) # Normalised self term delta(rA=rB)=1
        G0 = 1j * k / (6 * np.pi) * np.identity(3)  # Normalisation chosen to have Gamma_ii = Gamma_0 and no shift

    return G0


#%% Green's tensor

#%%% Fiber equation

def WR(nu, beta, eta1_norm, eta2_norm, k1_norm, k2_norm):  # -> Scalar complex function.

    """
    This function is the characteristic equation of the optical fiber for the guided modes.
    It returns a complex value.
    ----------
    input:
        
        nu : mode.
        beta : dimensionless integration point (physically: longitudinal propagation constant).
        eta i_norm = eta_i*a : dimensionless wave-vector transverse to the fiber axis.
        k i_norm = k_i*a dimensionless wave-vector along the fiber axis.
    
    output:
        
        W : Optical fiber characteristic equation solution.
        
    """

    # Bessel functions
    J1 = jv(nu, eta1_norm)  # Real value.
    H2 = hankel1(nu, eta2_norm)  # Complex value.

    # H2 = _numba_hankel1(nu, eta2_norm) # Complex value.

    # Derivatives of the Bessel functions
    JD1 = jvp(nu, eta1_norm)  # Real value.
    HD2 = h1vp(nu, eta2_norm)  # Complex value.
    # HD2 = _numba_derivative_hankel1(nu, eta2_norm) # Complex value.

    # Optical fiber characteristic equation (transcendental equation).
    W = -(nu * beta) ** 2 * (1 / (eta2_norm ** 2) - 1 / (eta1_norm ** 2)) ** 2 \
        + (JD1 / (eta1_norm * J1) - HD2 / (eta2_norm * H2)) * (
                k1_norm ** 2 * JD1 / (eta1_norm * J1) - k2_norm ** 2 * HD2 / (eta2_norm * H2))

    return W  # Complex value.


#%%% Integrands and useful functions outside fiber

# Branch integrand
def I_branch(beta_imag, nu, k1, k2, r_vect, r_s):  # -> Matrix (3, 3) with complex values.
    """
    The integral over the vertical segment (k0, Rc).
    This integral contributes to frequency shift and not decay of the system.
    NOTE: The integration routine takes in float numbers for the integration limit values!
          So the integration contour must be real!
    """
    branch_beta = 1j * beta_imag + k2

    Int_B = 2 * IGA(branch_beta, nu, k1, k2, r_vect, r_s).imag

    return Int_B


# Quarter-circle integrals
def I_C(theta, nu, k1, k2, r_vect, r_s, Rc, delta):  # -> Matrix (3, 3) with complex values.
    """
        The integral on the right semicircle (0, pi/2).
        This integral contributes to the frequency shifts only (?)
        NOTE: The integration routine takes in float numbers for the integration limit values!
              So the integration contour must be real!
    """
    circ_beta = Rc * (cos(theta) + 1j * sin(theta)) + k2 - delta * 1j
    # print(circ_beta)

    # delt_circ_beta = delta*(cos(theta) + 1j*sin(theta))-k2

    Int_C = 1j * Rc * np.exp(1j * theta) * IGA(circ_beta, nu, k1, k2, r_vect, r_s)

    return Int_C


def I_CC(theta, nu, k1, k2, r_vect, r_s, Rc, delta):  # -> Matrix (3, 3) with complex values.
    """
        The integral on the left semicircle (pi/2, pi).
        This integral contributes to the frequency shifts only (?)
        NOTE: The integration routine takes in float numbers for the integration limit values!
              So the integration contour must be real!
    """
    circ_beta = Rc * (cos(theta) + 1j * sin(theta)) - k2 + delta * 1j
    # print(circ_beta)

    # delt_circ_beta = delta*(cos(theta) + 1j*sin(theta))+k2

    Int_CC = 1j * Rc * np.exp(1j * theta) * IGA(circ_beta, nu, k1, k2, r_vect, r_s)

    return Int_CC


# Normal integrand
def IGA(beta, nu, k1, k2, r_vect, r_s, a=1):  # -> Matrix (3, 3) with complex values.

    """
    Scattering Green's tensor integrand calculation (in cartesian coordinates) 
    when the field source and the observation point are in the same subspace.
    ----------
    input:
        
        nu : mode.
        beta : integration point (physically: longitudinal propagation constant).
        k1 = n_f*k0 : wave-vector inside the fiber.
        k2 = n_vacuum*k0 = 1*k0 : wave-vector outside the fiber.
        r_vect : position to calculate the field vector in cylindrical coordinates.
        r_s : position vector of the source in cylindrical coordinates.
        
    output:
        
        IGA : integrand value for a given beta, nu, k0, index of refraction, r_vect and r_s.
            
    """

    # The factor 1j in front of Eta2 allows us to force python to choose the correct branch cut!
    Eta1 = a * np.emath.sqrt(k1 ** 2 - beta ** 2)  # Real positive value
    Eta2 = a * 1j * np.emath.sqrt(beta ** 2 - k2 ** 2)  # Complex value

    if Eta2.imag < 0:
        print("Branch cut problem!")

    k1 = k1 * a  # Normalised wave-vector inside the fiber.
    k2 = k2 * a  # Normalised wave-vector in vacuum.

    beta = a * beta
    
    # Observation vector
    r, phi, z = r_vect  # Cylindrical components.
    r_vect = r_vect / a  # Normalised observation point.

    # Source vector.
    rs, phi_s, zs = r_s  # Cylindrical components.
    r_s = r_s / a  # Normalised source point.

    # Scalar coefficients call.
    [AR, BR, CR] = scalar_coeffs(nu, beta, Eta1, Eta2, k1, k2)

    # Vector coefficients call.
    [M, N, M_conj, N_conj] = Vector_field_coeffs(r_vect, r_s, nu, beta, Eta2)

    term1 = (AR * M + BR * N)
    term2 = (CR * N + BR * M)
    
    # version 1 -> exponential phases calculated inside Vector field coeff functions
    
    # Int_GA = (1j / (8 * pi * Eta2 ** 2)) * (np.outer(term1, M_conj)
    #                                         + np.outer(term2, N_conj))  # Integrand calculation.
    
    # version 2 -> exponential phases calculated here, outside Vector field coeff functions
    Int_GA = (1j / (8 * pi * Eta2 ** 2) * (np.outer(term1, M_conj)
                                            + np.outer(term2, N_conj))  # Integrand calculation.
              * cmath.exp(1j * (nu * (phi-phi_s) + beta * (z-zs))))
    
    return Int_GA


def Vector_field_coeffs(r_vect, r_s, nu, beta, eta, a=1):  # -> 4 vectors of size (3, 1).

    """
    Vector field coefficients calculation (in cartesian coordinates) when the field source
    and the observation point are in the same subspace.
    ----------
    input :
        
        nu : mode.
        beta = a*beta : dimensionless integration point (physically: longitudinal propagation constant).
        eta = a*eta : dimensionless transverse propagation constant.
        r_vect = r_vect/a : dimensionless position to calculate the field vector in cylindrical coordinates!
        r_s = r_s/a : dimensionless position vector of the source in cylindrical coordinates!
    
    output:
        
        M : TE (transverse electric) field vector.
        N : TM (transverse magnetic) field vector.
        M_conj : Mbar, which conjugates the expression of M, except for the Hankel fct.
        N_conj : Nbar, which conjugates the expression of M, except for the Hankel fct.
            
    """

    # Observation vector.
    r, phi, z = r_vect  # Cylindrical components.

    er = np.array([cos(phi), sin(phi), 0])  # Radial unity vector.
    ephi = np.array([-sin(phi), cos(phi), 0])  # Angular unity vector.
    ez = np.array([0, 0, 1])  # Axis unity vector

    # Hankel functions and derivatives for the observation vector.
    Hn = hankel1(nu, eta * r)
    # Hn = _numba_hankel1(nu, eta*r)
    Hn_prime = h1vp(nu, eta * r)
    # Hn_prime = _numba_derivative_hankel1(nu, eta*r)

    # Source vector.
    rs, phi_s, zs = r_s  # Cylindrical components.

    er_s = np.array([cos(phi_s), sin(phi_s), 0])  # Radial unity vector.
    ephi_s = np.array([-sin(phi_s), cos(phi_s), 0])  # Angular unity vector.
    ez_s = np.array([0, 0, 1])  # Axis unity vector.

    # Hankel functions and derivatives for the source vector.
    Hn_s = hankel1(nu, eta * rs)
    # Hn_s = _numba_hankel1(nu, eta*rs)
    Hn_prime_s = h1vp(nu, eta * rs)
    # Hn_prime_s = _numba_derivative_hankel1(nu, eta*rs)

    # Vector fields

    M = (1 / a) * ((1j * nu / r) * Hn * er - eta * Hn_prime * ephi) 
        # * cmath.exp(1j * (nu * phi + beta * z)) # uncomment for version 1

    N = (1 / a) * (1 / cmath.sqrt(eta ** 2 + beta ** 2)) * (
            1j * eta * beta * Hn_prime * er - (nu * beta / r) * Hn * ephi + eta ** 2 * Hn * ez) 
        # * cmath.exp( 1j * (nu * phi + beta * z)) # uncomment for version 1

    M_conj = (1 / a) * ((-1j * nu / rs) * Hn_s * er_s - eta * Hn_prime_s * ephi_s) 
        # * cmath.exp(-1j * (nu * phi_s + beta * zs)) # uncomment for version 1

    N_conj = (1 / a) * (1 / cmath.sqrt(eta ** 2 + beta ** 2)) * (-1j * eta * beta * Hn_prime_s * er_s - (
            nu * beta / rs) * Hn_s * ephi_s + eta ** 2 * Hn_s * ez_s) 
        # * cmath.exp(-1j * (nu * phi_s + beta * zs)) # uncomment for version 1

    return [M, N, M_conj, N_conj]


def scalar_coeffs(nu, beta, eta1_norm, eta2_norm, k1_norm, k2_norm, a=1):  # -> 3 scalar coefficients.

    """
    Scalar field coefficients calculation (in cartesian coordinates) when the field source
    and the observation point are in the same subspace.
    ----------
    input:
        
        nu : mode.
        beta = a*beta : dimensionless integration point (physically: longitudinal propagation constant).
        eta i_norm = eta_i*a : dimensionless transverse propagation constant in medium i (1: fiber, 2: vacuum).
        k i_norm = k_i*a : normalized wave-vector in medium i (1: fiber, 2: vacuum).
        
    output:
        
        A = R_MM : reflection rate of a TE mode into a TE mode.
        B = R_MN : reflection rate of a TM mode into a TE mode.
        C = R_NN : reflection rate of a TM mode into a TM mode.
        D = R_Nm = B : reflection rate of a TE mode into a TM mode.
        
    """

    # Bessel functions
    J1 = jv(nu, eta1_norm)  # Real value.
    J2 = jv(nu, eta2_norm)  # Complex value.

    # H2 = Hankel_n(nu, eta2*a)
    H2 = hankel1(nu, eta2_norm)
    # H2 = _numba_hankel1(nu, eta2_norm) # Complex value.

    # Derivatives of the Bessel functions
    JD1 = jvp(nu, eta1_norm)  # Real value.
    JD2 = jvp(nu, eta2_norm)  # Complex value.

    # HD2 = Hankel_n_prime(nu, eta2*a)
    HD2 = h1vp(nu, eta2_norm)
    # HD2 = _numba_derivative_hankel1(nu, eta2_norm) # Complex value.

    # Optical fiber characteristic equation function call.
    W = WR(nu, beta, eta1_norm, eta2_norm, k1_norm, k2_norm)

    # Scalar coefficients (complex values).

    A = (1 / W) * (J2 / H2) * ((nu * beta * a) ** 2 * (1 / (eta2_norm ** 2) - 1 / (eta1_norm ** 2)) ** 2
                               - (JD1 / (eta1_norm * J1) - JD2 / (eta2_norm * J2)) * (
                                       (k1_norm ** 2 * JD1) / (eta1_norm * J1) - (k2_norm ** 2 * HD2) / (
                                       eta2_norm * H2)))

    B = (1 / W) * (J2 / H2) * (k2_norm * nu * beta * a / eta2_norm) * (
            1 / (eta2_norm ** 2) - 1 / (eta1_norm ** 2)) * (JD2 / J2 - HD2 / H2)

    C = (1 / W) * (J2 / H2) * ((nu * beta * a) ** 2 * (1 / (eta2_norm ** 2) - 1 / (eta1_norm ** 2)) ** 2
                               - (JD1 / (eta1_norm * J1) - HD2 / (eta2_norm * H2)) * (
                                       (k1_norm ** 2 * JD1) / (eta1_norm * J1) - (k2_norm ** 2 * JD2) / (
                                       eta2_norm * J2)))

    return [A, B, C]  # D = B


#%%% Integrands and useful functions inside fiber

# Branch integrand
def I_branch_int(beta_imag, nu, k1, k2, r_vect, r_s):  # -> Matrix (3, 3) with complex values.
    """
    The integral over the vertical segment (k0, Rc).
    This integral contributes to frequency shift and not decay of the system.
    NOTE: The integration routine takes in float numbers for the integration limit values!
          So the integration contour must be real!
    """
    branch_beta = 1j * beta_imag + k2

    Int_B = 2 * IGA_int(branch_beta, nu, k1, k2, r_vect, r_s).imag

    return Int_B


# Quarter-circle integrals
def I_C_int(theta, nu, k1, k2, r_vect, r_s, Rc, delta):  # -> Matrix (3, 3) with complex values.
    """
        The integral on the right semicircle (0, pi/2).
        This integral contributes to the frequency shifts only (?)
        NOTE: The integration routine takes in float numbers for the integration limit values!
              So the integration contour must be real!
    """

    circ_beta = Rc * (cos(theta) + 1j * sin(theta)) + k2 - delta * 1j
    # print(circ_beta)

    # delt_circ_beta = delta*(cos(theta) + 1j*sin(theta))-k2

    Int_C = 1j * Rc * np.exp(1j * theta) * IGA_int(circ_beta, nu, k1, k2, r_vect, r_s)

    return Int_C


def I_CC_int(theta, nu, k1, k2, r_vect, r_s, Rc, delta):  # -> Matrix (3, 3) with complex values.
    """
        The integral on the left semicircle (pi/2, pi).
        This integral contributes to the frequency shifts only (?)
        NOTE: The integration routine takes in float numbers for the integration limit values!
              So the integration contour must be real!
    """

    circ_beta = Rc * (cos(theta) + 1j * sin(theta)) - k2 + delta * 1j
    # print(circ_beta)

    # delt_circ_beta = delta*(cos(theta) + 1j*sin(theta))+k2

    Int_CC = 1j * Rc * np.exp(1j * theta) * IGA_int(circ_beta, nu, k1, k2, r_vect, r_s)

    return Int_CC


#  Normal integrand
def IGA_int(beta, nu, k1, k2, r_vect, r_s, a=1):  # -> Matrix (3, 3) with complex values.
    """
    Scattering Green's tensor integrand calculation (in cartesian coordinates) when the field source
    and the observation point are in different subspaces, i.e: the source dipole in vacuum and the
    observation point inside the fiber.
    ----------
    input:
            nu : mode.
            beta : integration point (physically: longitudinal propagation constant).
            k1 = n_f*k0 : wave-vector inside the fiber.
            k2 = n_vacuum*k0 = 1*k0 : wave-vector outside the fiber.
            r_vect : position to calculate the field vector in cylindrical coordinates.
            r_s : position vector of the source in cylindrical coordinates.

    output:
            IGA_int : integrand value for a given beta, nu, k0, index of refraction, r_vect and r_s.
    """

    # The factor 1j in front allows us to force python to choose the correct branch cut!
    Eta1 = a * np.emath.sqrt(k1 ** 2 - beta ** 2)  # !!!
    Eta2 = a * 1j * np.emath.sqrt(beta ** 2 - k2 ** 2)  # !!!
    k1 = k1 * a
    k2 = k2 * a

    beta = a * beta

    # Observation vector
    r, phi, z = r_vect  # cylindrical
    r_vect = r_vect / a  # Normalized observation vector

    # Source vector
    rs, phi_s, zs = r_s
    r_s = r_s / a  # Normalized source vector

    [AT, BT, CT, DT] = scalar_coeffs_int(nu, beta, Eta1, Eta2, k1, k2)  # !!!

    [M, N, M_conj, N_conj] = Vector_field_coeffs_int(r_vect, r_s, nu, beta, Eta1)

    term1 = (AT * M + BT * N)
    term2 = (CT * N + DT * M)

    # version 1 -> exponential phases calculated inside Vector field coeff functions
    
    # Int_GA = (1j / (8 * pi * Eta2 ** 2)) * (np.outer(term1, M_conj)
    #                                         + np.outer(term2, N_conj))  # Integrand calculation.
    
    # version 2 -> exponential phases calculated here, outside Vector field coeff functions
    Int_GA = (1j / (8 * pi * Eta2 ** 2) * (np.outer(term1, M_conj)
                                            + np.outer(term2, N_conj))  # Integrand calculation.
              * cmath.exp(1j * (nu * (phi-phi_s) + beta * (z-zs))))

    return Int_GA


def Vector_field_coeffs_int(r_vect, r_s, nu, beta, eta, a=1):  # -> 4 vectors of size (3, 1)

    """
    Vector field coefficients calculation (in cartesian coordinates) when the field source is outside
    the fiber and the observation point is inside the fiber.
    ----------
    input :

        nu : mode.
        beta = a*beta : dimensionless integration point (physically: longitudinal propagation constant).
        eta = a*eta : dimensionless transverse propagation constant.
        r_vect = r_vect/a : dimensionless position to calculate the field vector in cylindrical coordinates!
        r_s = r_s/a : dimensionless position vector of the source in cylindrical coordinates!

    output:

        M : TE (transverse electric) field vector.
        N : TM (transverse magnetic) field vector.
        M_conj : Mbar, which conjugates the expression of M, except for the Hankel fct.
        N_conj : Nbar, which conjugates the expression of M, except for the Hankel fct.

    """
    # Observation vector
    r, phi, z = r_vect  # cylindrical

    er = np.array([cos(phi), sin(phi), 0])  # Radial unity vector
    ephi = np.array([-sin(phi), cos(phi), 0])  # Angular unity vector
    ez = np.array([0, 0, 1])  # Axis unity vector

    Jn = jv(nu, eta * r)
    Jn_prime = jvp(nu, eta * r)

    # Source vector
    rs, phi_s, zs = r_s

    er_s = np.array([cos(phi_s), sin(phi_s), 0])  # Radial unity vector
    ephi_s = np.array([-sin(phi_s), cos(phi_s), 0])  # Angular unity vector
    ez_s = np.array([0, 0, 1])  # Axis unity vector

    Jn_s = jv(nu, eta * rs)
    Jn_prime_s = jvp(nu, eta * rs)

    M = a * ((1j * nu / r) * Jn * er - eta * Jn_prime * ephi) 
        # * cmath.exp(1j * (nu * phi + beta * z)) # uncomment for version 1

    N = (1 / a) * (1 / cmath.sqrt(eta ** 2 + beta ** 2)) * (
            1j * eta * beta * Jn_prime * er - (nu * beta / r) * Jn * ephi + eta ** 2 * Jn * ez) 
        # * cmath.exp(1j * (nu * phi + beta * z)) # uncomment for version 1

    M_conj = a * ((-1j * nu / rs) * Jn_s * er_s - eta * Jn_prime_s * ephi_s) 
        # * cmath.exp(-1j * (nu * phi_s + beta * zs)) # uncomment for version 1

    N_conj = (1 / a) * (1 / cmath.sqrt(eta ** 2 + beta ** 2)) * (-1j * eta * beta * Jn_prime_s * er_s - (
            nu * beta / rs) * Jn_s * ephi_s + eta ** 2 * Jn_s * ez_s) 
        # * cmath.exp(-1j * (nu * phi_s + beta * zs)) # uncomment for version 1

    return [M, N, M_conj, N_conj]


def scalar_coeffs_int(nu, beta, eta1_norm, eta2_norm, k1_norm, k2_norm):  # -> 3 scalar coefficients.

    """
        Scalar field coefficients calculation (in cartesian coordinates) when the field source
        and the observation point are in the same subspace.
        ----------
        input:

            nu : mode.
            beta = a*beta : dimensionless integration point (physically: longitudinal propagation constant).
            eta i_norm = eta_i*a : dimensionless transverse propagation constant in medium i (1: fiber, 2: vacuum).
            k i_norm = k_i*a : normalized wavevector in medium i (1: fiber, 2: vacuum).

        output:

            A = T_MM : rate of reflection of a TE mode into a TE mode.
            B = T_MN : rate of reflection of a TM mode into a TE mode (?)
            C = T_NN: rate of reflection of a TM mode into a TM mode.
            D = T_Nm : rate of reflection of a TE mode into a TM mode (?)

    """

    # Bessel functions
    J1 = jv(nu, eta1_norm)
    J2 = jv(nu, eta2_norm)

    # H2 = Hankel_n(nu, eta2*a)
    H2 = hankel1(nu, eta2_norm)  # complex

    # Derivatives of the Bessel functions
    JD1 = jvp(nu, eta1_norm)
    JD2 = jvp(nu, eta2_norm)

    # HD2 = Hankel_n_prime(nu, eta2*a)
    HD2 = h1vp(nu, eta2_norm)  # complex

    W = WR(nu, beta, eta1_norm, eta2_norm, k1_norm, k2_norm)

    A = (1 / W) * (J2 / J1) * eta2_norm / eta1_norm ** 2 * (
            ((k1_norm ** 2 * JD1) / (eta1_norm * J1) - (k2_norm ** 2 * HD2) / (eta2_norm * H2)) * (
            JD2 / J2 - HD2 / H2))

    C = (k1_norm * k2_norm / W) * (J2 / J1) * eta2_norm / eta1_norm ** 2 * (
            (JD1 / (eta1_norm * J1) - HD2 / (eta2_norm * H2)) * (JD2 / J2 - HD2 / H2))

    D = (k1_norm / W) * nu * beta * (J2 / J1) * (nu * beta) ** 2 * (
            1 / (eta2_norm ** 2) - 1 / (eta1_norm ** 2)) ** 2 * (JD2 / J2 - HD2 / H2)

    B = (k1_norm / k2_norm) * D

    return [A, B, C, D]


#%%% Green's tensor outside fiber

def _Gng(r_vect, r_s, k0, Nmax, n_f=1.45, verbose="False", w=1, Rc=20):  # -> Matrix (3, 3) with complex values.
    """
    Radiative modes contributions to the nano-fiber Green's tensor when the observation point
    and the source point are both outside the fiber.
    -------------------------
    input:
            k0 : wave-vector of light
            r_vect : position to calculate the field vector in cartesian coordinates
            r_s : position vector of the source in cartesian coordinates
            Nmax : [-Nmax, Nmax] Number of radiative modes considered.
            n_f = 1.45 : index of refraction of silica -> non-lossy material
            w = 1, 2, ..., cpu_count  : workers for integration paralleliZation
    output:
            G_non_guided: result of the integration around the contour on the complex plane.

    NOTE: Gauss-Kronrod SciPy integration method
    """

    k1 = n_f * k0  # Magnitude of the wavevector inside the fiber.
    k2 = k0  # Magnitude of the wave-vector outside the fiber.

    # Cartesian coordinates
    (x, y, z) = r_vect
    (xs, ys, zs) = r_s

    # Conversion of vectors to cylindrical coordinates of vectors for function IGA and I_branch.
    (r, phi, z) = cartesian_to_cylindrical(x, y, z)
    (rs, phi_s, zs) = cartesian_to_cylindrical(xs, ys, zs)

    r_vect = np.array([r, phi, z])
    r_s = np.array([rs, phi_s, zs])

    # Cylindrical coordinates.
    # (r, phi, z) = r_vect
    # (rs, phi_s, zs) = r_s

    if verbose == "True":
        print("Calculating radiative mode contribution... \n")

    # Rc = 20  # Largest imaginary value for the vertical branch. Rc >> 2.25 (what is this qty?)
    delta = 1e-6  # Smallest imaginary value for the vertical branch.

    # C9 = np.linspace(delta, Rc, num=10000) # Horizontal branch of the contour.
    # C8 = np.linspace(-k0+1e-6, k0-1e-6, num=10000) # Horizontal branch of the contour.

    nu = np.arange(-Nmax, Nmax + 1, 1)  # mode list for truncated summation
    # print(nu)

    Ir = np.zeros((3, 3))
    Ib = np.zeros((3, 3))
    Ic = np.zeros((3, 3))
    Icc = np.zeros((3, 3))
    
    for nu_value in nu:

        if verbose == "True":
            print("mode: ", nu_value, "\n")

        if zs - z <= 0:  # source to the left

            # Branch -> contributes to frequency shift

            if z != zs:
                # Note: This integration routine needs to have a real valued interval of integration.
                # delta = initial point of the integration contour; Rc = final point of the integration contour
                # args = arguments needed for IGA

                Integ1, err1 = quad_vec(I_branch, delta, Rc, args=(nu_value, k1, k2, r_vect, r_s), workers=w)
                # print(Integ1)
                Ib = Ib + Integ1

            # Horizontal Contour on top of the real axis -> contributes to decay rate AND frequency shift

            # Note: This integration routine needs to have a real valued interval of integration.
            # -k0+delta = initial point of the integration contour; k0-delta = final point of the integration contour
            # args = arguments needed for IGA

            Integ2, err2 = quad_vec(IGA, -k0 + delta, k0 - delta, args=(nu_value, k1, k2, r_vect, r_s), workers=w)
            # print(Integ1)
            Ir = Ir + Integ2

        elif zs - z > 0:

            # Branch -> contributes to frequency shift

            # Note: This integration routine needs to have a real valued interval of integration.
            # delta = initial point of the integration contour; Rc = final point of the integration contour
            # args = arguments needed for IGA

            Integ1, err1 = quad_vec(I_branch, delta, Rc, args=(nu_value, k1, k2, r_s, r_vect), workers=w)
            # print(Integ1)
            Ib = Ib + Integ1

            # Horizontal Contour on top of the real axis -> contributes to decay rate and frequency shift

            # Note: This integration routine needs to have a real valued interval of integration.
            # -k0+delta = initial point of the integration contour; k0-delta = final point of the integration contour
            # args = arguments needed for IGA

            Integ2, err2 = quad_vec(IGA, -k0 + delta, k0 - delta, args=(nu_value, k1, k2, r_s, r_vect), workers=w)
            # print(Integ1)
            Ir = Ir + Integ2

    G_non_guided = -Ir - Ib - Ic - Icc  # *1/(4*np.pi*k0**2)

    if verbose == "True":
        print(5 * "--------")

    # if np.array_equal(r_vect, r_s):
    #
    #     return 1 / 2 * (G_non_guided + np.transpose(np.conjugate(G_non_guided)))

    if zs - z > 0:

        return np.transpose(G_non_guided)  # np.transpose(np.conjugate(G_non_guided))

    elif zs - z <= 0:

        return G_non_guided


def _Gg(r_vect, r_s, k0, index, TE, TM, HE, EH, Nu_max=5, n_f=1.45, verbose="False"):
    """
    Guided modes contributions to the nano-fiber Green's tensor.
    ----------
        input:

            k0 : wave-vector of light.
            r_vect : position to calculate the field vector in cartesian coordinates.
            r_s : position vector of the source in cartesian coordinates.
            index :
            TE, TM: precalculated lists with beta values of TE and TM modes
            HE, EH : precalculated lists with beta values of HE and EH modes
            N_max : [0, Nmax] Number of considered guided modes.
            n_f = 1.45 : index of refraction of silica -> non-lossy material
            mode : type of mode we want to follow; TE, TM, HE, or EH (for future implementation).
                    Default: no mode distinction.

        output:

            G_guided: result of the residue calculation.

    """

    if verbose == "True":
        print("Calculating guided mode contribution... \n")

    k1 = n_f * k0  # Magnitude of the wave-vector inside the fiber.
    k2 = k0  # Magnitude of the wave-vector outside the fiber.

    # When the pole determination was done on a lambda list, this part allows us to select the row of
    # the TE, TM, HE and EH matrices corresponding to that k0 value.

    # k0_index = np.abs(k0_list - k0).argmin()
    # print(k0_index)
    k0_index = index

    # Cartesian coordinates
    (x, y, z) = r_vect
    (xs, ys, zs) = r_s

    # Conversion of vectors to cylindrical coordinates of vectors for function IGA and I_branch.
    (r, phi, z) = cartesian_to_cylindrical(x, y, z)
    (rs, phi_s, zs) = cartesian_to_cylindrical(xs, ys, zs)

    r_vect = np.array([r, phi, z])
    r_s = np.array([rs, phi_s, zs])

    # Cylindrical coordinates.
    # (r, phi, z) = r_vect
    # (rs, phi_s, zs) = r_s

    if verbose == "True":
        print("Residue calculations... \n")

    step = 1e-4  # Pole approach discretization step for residue calculation >> Pole search_step

    Nmax = Nu_max
    nu = np.arange(0, Nmax+1, 1)  # mode list for truncated summation
    # print(nu)

    # Mode selection
    # mu_value = 0
    # nu_value = 1

    # Initialisation for residue calculation
    Res_guided_poles = 1j * np.zeros((3, 3))
    Res_guided_poles_TE = 1j * np.zeros((3, 3))
    Res_guided_poles_TM = 1j * np.zeros((3, 3))
    Res_guided_poles_HE = 1j * np.zeros((3, 3))
    Res_guided_poles_EH = 1j * np.zeros((3, 3))

    V = len(HE[0][0])

    # Loop over different types of modes
    for nu_value in nu:
    # for nu_value in range(0, 1):  # Selection of the mode type

        # print("nu = {} ".format(nu_value))

        # Loop over different beta solutions
        for mu_value in range(V):
        # for mu_value in range(0, 1):

            # print(mu_value)

            if nu_value == 0:  # TE and TM modes

                # print("nu is 0")

                # TE modes---------------------------------

                # print(TE[k0_index][mu_value])
                beta_value_TE = TE[k0_index][mu_value]

                # Contributions from poles in [k0 + step, n_f * k0 - step]
                if beta_value_TE != 0:  # beta_value_min = k0 > 0!

                    # print(beta_value_TE)
                    # print("TE \n")

                    if zs - z <= 0:

                        # Residue calculation near the pole for a right propagating wave.
                        Res_guided_poles_TE += 2j * np.pi * step * IGA(beta_value_TE + step,
                                                                       nu_value, k1, k2, r_vect, r_s)

                    elif zs - z > 0:

                        # Residue calculation near the pole for a left propagating wave.
                        Res_guided_poles_TE += 2j * np.pi * step * IGA(beta_value_TE + step,
                                                                       nu_value, k1, k2, r_s, r_vect)

                    # print(Res_guided_poles_TE)
                    # print("\n")

                # TM modes---------------------------------

                # print(TM[k0_index][mu_value])
                beta_value_TM = TM[k0_index][mu_value]

                # Contributions from poles in [k0 + step, n_f * k0 - step]
                if beta_value_TM != 0:  # beta_value_min = k0 > 0!

                    # print(beta_value_TM)
                    # print("TM \n")

                    if zs - z <= 0:

                        # Residue calculation near the pole for a right propagating wave.
                        Res_guided_poles_TM += 2j * np.pi * step * IGA(beta_value_TM + step,
                                                                       nu_value, k1, k2, r_vect, r_s)

                    elif zs - z > 0:

                        # Residue calculation near the pole for a left propagating wave.
                        Res_guided_poles_TM += 2j * np.pi * step * IGA(beta_value_TM + step,
                                                                       nu_value, k1, k2, r_s, r_vect)

                    # print(Res_guided_poles_TM)
                    # print("\n")

            else:  # HE and EH modes

                # print("nu is not 0")

                EH_nu = EH[nu_value]
                HE_nu = HE[nu_value]

                # HE modes---------------------------------

                # print(HE_nu[k0_index][mu_value])
                beta_value_HE = HE_nu[k0_index][mu_value]

                # Contributions from poles in [k0 + step, n_f * k0 - step]            
                if beta_value_HE != 0:  # beta_value_min = k0 > 0!

                    # print(beta_value_HE)
                    # print("HE \n")

                    if zs - z <= 0:

                        # Residue calculation near the pole for a right propagating wave, with polarization = +nu.
                        Res_guided_poles_HE += 2j * np.pi * step * IGA(beta_value_HE + step,
                                                                       nu_value, k1, k2, r_vect, r_s)
                        # print(Res_guided_poles_HE)
                        # print("\n")

                        # Residue calculation near the pole for a right propagating wave, with polarization = -nu.
                        Res_guided_poles_HE += 2j * np.pi * step * IGA(beta_value_HE + step,
                                                                       -nu_value, k1, k2, r_vect, r_s)
                        # print(abs(Res_guided_poles_HE))
                        # print("\n")

                    elif zs - z > 0:

                        # Residue calculation near the pole for a left propagating wave, with polarization = +nu.
                        Res_guided_poles_HE += 2j * np.pi * step * IGA(beta_value_HE + step,
                                                                       nu_value, k1, k2, r_s, r_vect)
                        # print(Res_guided_poles_HE)
                        # print("\n")

                        # Residue calculation near the pole for a left propagating wave, with polarization = -nu.
                        Res_guided_poles_HE += 2j * np.pi * step * IGA(beta_value_HE + step,
                                                                       -nu_value, k1, k2, r_s, r_vect)
                        # print(abs(Res_guided_poles_HE))
                        # print("\n")

                elif (beta_value_HE == 0) and k0 <= 1:  # The fundamental mode has no cut-off frequency!

                    # print("FLAG:", k0)
                    # print(step)

                    if zs - z <= 0:

                        beta_value_HE = k0 + 1e-5

                        # Residue calculation near the pole for a right propagating wave, with polarization = +nu.
                        Res_guided_poles_HE += 2j * np.pi * step * IGA(beta_value_HE + step,
                                                                       nu_value, k1, k2, r_vect, r_s)
                        # print(Res_guided_poles_HE)
                        # print("\n")

                        # Residue calculation near the pole for a right propagating wave, with polarization = -nu.
                        Res_guided_poles_HE += 2j * np.pi * step * IGA(beta_value_HE + step,
                                                                       -nu_value, k1, k2, r_vect, r_s)
                        # print(Res_guided_poles_HE)
                        # print("\n")

                    elif zs - z > 0:

                        beta_value_HE = k0 + 1e-5

                        # Residue calculation near the pole for a left propagating wave, with polarization = +nu.
                        Res_guided_poles_HE += 2j * np.pi * step * IGA(beta_value_HE + step,
                                                                       nu_value, k1, k2, r_s, r_vect)
                        # print(Res_guided_poles_HE)
                        # print("\n")

                        # Residue calculation near the pole for a left propagating wave, with polarization = -nu.
                        Res_guided_poles_HE += 2j * np.pi * step * IGA(beta_value_HE + step,
                                                                       -nu_value, k1, k2, r_s, r_vect)
                        # print(Res_guided_poles_HE)
                        # print("\n")

                # EH modes---------------------------------

                # print(EH_nu[k0_index][mu_value])
                beta_value_EH = EH_nu[k0_index][mu_value]

                # Contributions from poles in [k0 + step, n_f * k0 - step]
                if beta_value_EH != 0:  # beta_value_min = k0 > 0!

                    if zs - z <= 0:

                        # print(beta_value_EH)
                        # print("EH \n")

                        # Residue calculation near the pole for a right propagating wave, with polarization = +nu.
                        Res_guided_poles_EH += 2j * np.pi * step * IGA(beta_value_EH + step,
                                                                       nu_value, k1, k2, r_vect, r_s)
                        # print(Res_guided_poles_EH)
                        # print("\n")

                        # Residue calculation near the pole for a right propagating wave, with polarization = -nu.
                        Res_guided_poles_EH += 2j * np.pi * step * IGA(beta_value_EH + step,
                                                                       -nu_value, k1, k2, r_vect, r_s)
                        # print(Res_guided_poles_EH)
                        # print("\n")

                    elif zs - z > 0:

                        # print(beta_value_EH)
                        # print("EH \n")

                        # Residue calculation near the pole for a left propagating wave, with polarization = +nu.
                        Res_guided_poles_EH += 2j * np.pi * step * IGA(beta_value_EH + step,
                                                                       nu_value, k1, k2, r_s, r_vect)
                        # print(Res_guided_poles_EH)
                        # print("\n")

                        # Residue calculation near the pole for a left propagating wave, with polarization = -nu.
                        Res_guided_poles_EH += 2j * np.pi * step * IGA(beta_value_EH + step,
                                                                       -nu_value, k1, k2, r_s, r_vect)
                        # print(Res_guided_poles_EH)
                        # print("\n")

    # print(5*"....")
    # print(Res_guided_poles_EH, "\n")
    # print(Res_guided_poles_HE, "\n")

    Res_guided_poles = Res_guided_poles_EH + Res_guided_poles_HE + Res_guided_poles_TE + Res_guided_poles_TM
    # print(Res_guided_poles)

    # if np.array_equal(r_vect, r_s):
    #
    #     return 1 / 2 * (Res_guided_poles + np.transpose(np.conjugate(Res_guided_poles)))

    if zs - z <= 0:

        return Res_guided_poles

    elif zs - z > 0:

        return np.transpose(Res_guided_poles)  # np.transpose(np.conjugate(Res_guided_poles))


#%%% Green's tensor inside fiber

def _Gng_int(r_vect, r_s, k0, Nmax, n_f=1.45, verbose="False", w=1, Rc=20):
    """
    Radiative modes contributions to the nano-fiber Green's tensor when the observation point
    is insider the fiber and the source point is outside the fiber.
    -------------------------
    input:
            k0 : wave-vector of light
            r_vect : position to calculate the field vector in cartesian coordinates
            r_s : position vector of the source in cartesian coordinates
            Nmax : [-Nmax, Nmax] Number of radiative modes considered.
            n_f = 1.45 : index of refraction of silica -> non-lossy material
            w = 1, 2, ..., cpu_count : workers for integration parallelization
    output:
            G_non_guided: result of the integration around the contour on the complex plane.

    NOTE: Gauss-Kronrod SciPy integration method
    """

    k1 = n_f * k0  # Magnitude of the wave-vector inside the fiber.
    k2 = k0  # Magnitude of the wave-vector outside the fiber.

    # Cartesian coordinates
    (x, y, z) = r_vect
    (xs, ys, zs) = r_s

    # Conversion of vectors to cylindrical coordinates of vectors for function IGA and I_branch.
    (r, phi, z) = cartesian_to_cylindrical(x, y, z)
    (rs, phi_s, zs) = cartesian_to_cylindrical(xs, ys, zs)

    r_vect = np.array([r, phi, z])
    r_s = np.array([rs, phi_s, zs])

    # Cylindrical coordinates.
    # (r, phi, z) = r_vect
    # (rs, phi_s, zs) = r_s

    if verbose == "True":
        print("Calculating radiative mode contribution... \n")

    # Rc = 20  # Largest imaginary value for the vertical branch. Rc >> 2.25 (what is this qty?)
    delta = 1e-6  # Smallest imaginary value for the vertical branch.

    # C9 = np.linspace(delta, Rc, num=10000) # Horizontal branch of the contour.
    # C8 = np.linspace(-k0+1e-6, k0-1e-6, num=10000) # Horizontal branch of the contour.

    nu = np.arange(-Nmax, Nmax + 1, 1)  # mode list for truncated summation
    # print(nu)

    Ir = np.zeros((3, 3))
    Ib = np.zeros((3, 3))
    Ic = np.zeros((3, 3))
    Icc = np.zeros((3, 3))
    
    for nu_value in nu:

        if verbose == "True":
            print("mode: ", nu_value, "\n")

        # Branch -> contributes to frequency shift

        if zs - z <= 0:

            if z != zs:
                # Note: This integration routine needs to have a real valued interval of integration.
                # delta = initial point of the integration contour; Rc = final point of the integration contour
                # args = arguments needed for IGA

                Integ1, err1 = quad_vec(I_branch_int, delta, Rc, args=(nu_value, k1, k2, r_vect, r_s), workers=w)
                # print(Integ1)
                Ib = Ib + Integ1

            # Horizontal Contour on top of the real axis -> contributes to decay rate and frequency shift

            # Note: This integration routine needs to have a real valued interval of integration.
            # -k0+delta = initial point of the integration contour; k0-delta = final point of the integration contour
            # args = arguments needed for IGA
            Integ2, err2 = quad_vec(IGA_int, -k0 + delta, k0 - delta, args=(nu_value, k1, k2, r_vect, r_s), workers=w)
            # print(Integ1)
            Ir = Ir + Integ2

            # The following contribute to frequency shift
            # if np.array_equal(r_vect, r_s):
            if z == zs:
                # print("Special case r_vec = r_s!", flush = True)
                # print(r_vect, "\n" , flush = True)
                #  print(r_s, "\n" , flush = True)

                # Note: This integration routine needs to have a real valued interval of integration.
                # 0 = initial point of the integration contour; pi/2 = final point of the integration contour
                # args = arguments needed for IGA
                Integ3, err3 = quad_vec(I_C_int, 0, np.pi / 2, args=(nu_value, k1, k2, r_vect, r_s, Rc, delta), workers=w)
                # print(Integ3)
                Ic = Ic + Integ3

                # Note: This integration routine needs to have a real valued interval of integration.
                # pi/2 = initial point of the integration contour; pi = final point of the integration contour
                # args = arguments needed for IGA
                Integ4, err4 = quad_vec(I_CC_int, np.pi / 2, np.pi, args=(nu_value, k1, k2, r_vect, r_s, Rc, delta), workers=w)
                # print(Integ4)
                Icc = Icc + Integ4

        elif zs - z > 0:

            # Note: This integration routine needs to have a real valued interval of integration.
            # delta = initial point of the integration contour; Rc = final point of the integration contour
            # args = arguments needed for IGA

            Integ1, err1 = quad_vec(I_branch_int, delta, Rc, args=(nu_value, k1, k2, r_s, r_vect), workers=w)
            # print(Integ1)
            Ib = Ib + Integ1

            # Horizontal Contour on top of the real axis -> contributes to decay rate and frequency shift

            # Note: This integration routine needs to have a real valued interval of integration.
            # -k0+delta = initial point of the integration contour; k0-delta = final point of the integration contour
            # args = arguments needed for IGA
            Integ2, err2 = quad_vec(IGA_int, -k0 + delta, k0 - delta, args=(nu_value, k1, k2, r_s, r_vect), workers=w)
            # print(Integ1)
            Ir = Ir + Integ2

    G_non_guided = -Ir - Ib - Ic - Icc  # *1/(4*np.pi*k0**2)

    if verbose == "True":
        print(5 * "--------")

    # if np.array_equal(r_vect, r_s):
    #
    #     return 1 / 2 * (G_non_guided + np.transpose(np.conjugate(G_non_guided)))

    if zs - z > 0:

        return np.transpose(G_non_guided)  # np.transpose(np.conjugate(G_non_guided))

    elif zs - z <= 0:

        return G_non_guided


def _Gg_int(r_vect, r_s, k0, index, TE, TM, HE, EH, Nu_max=5, n_f=1.45, verbose="False"):
    """
    Guided modes contributions to the nano-fiber Green's tensor.
    ----------
    k0 = wave-vector of light.
    r_vect = position to calculate the field vector in cartesian coordinates.
    r_s = position vector of the source in cartesian coordinates.
    mode = type of mode we want to follow; TE, TM, HE, or EH.
            Default: no mode distinction.
    """

    if verbose == "True":
        print("Calculating guided mode contribution... \n")

    # global n_f, k0_list, TE, TM, HE, EH, V, Nu_max

    k1 = n_f * k0  # Magnitude of the wave-vector inside the fiber.
    k2 = k0  # Magnitude of the wave-vector outside the fiber.

    # When the pole determination was done on a lambda list, this part allows us to select the row of
    # the TE, TM, HE and EH matrices corresponding to that k0 value.

    k0_index = index
    # k0_index = np.abs(k0_list - k0).argmin()
    # print(k0_index)

    # Cartesian coordinates
    (x, y, z) = r_vect
    (xs, ys, zs) = r_s

    # Conversion of vectors to cylindrical coordinates of vectors for function IGA and I_branch.
    (r, phi, z) = cartesian_to_cylindrical(x, y, z)
    (rs, phi_s, zs) = cartesian_to_cylindrical(xs, ys, zs)

    r_vect = np.array([r, phi, z])
    r_s = np.array([rs, phi_s, zs])

    # Cylindrical coordinates.
    # (r, phi, z) = r_vect
    # (rs, phi_s, zs) = r_s

    if verbose == "True":
        print("Residue calculations... \n")

    step = 1e-4  # Pole approach discretization step for residue calculation >> Pole search_step

    Nmax = Nu_max
    nu = np.arange(0, Nmax, 1)  # mode list for truncated summation
    # print(nu)

    # Mode selection
    # mu_value = 0
    # nu_value = 1

    # Initialisation for residue calculation
    Res_guided_poles = 1j * np.zeros((3, 3))
    Res_guided_poles_TE = 1j * np.zeros((3, 3))
    Res_guided_poles_TM = 1j * np.zeros((3, 3))
    Res_guided_poles_HE = 1j * np.zeros((3, 3))
    Res_guided_poles_EH = 1j * np.zeros((3, 3))

    V = len(HE[0][0])

    # Loop over different types of modes
    for nu_value in nu:

        # for nu_value in range(0, 1):  # Selection of mode type

        # print("nu = {} ".format(nu_value))

        # Loop over different beta solutions
        for mu_value in range(V):

            # print(mu_value)

            if nu_value == 0:  # TE and TM modes

                # print("nu is 0")

                # TE modes-------------------

                # print(TE[k0_index][mu_value])
                beta_value_TE = TE[k0_index][mu_value]

                # Contributions from poles in [k0 + step, n_f * k0 - step]
                if beta_value_TE != 0:  # beta_value_min = k0 > 0!

                    # print(beta_value_TE)
                    # print("TE \n")

                    if zs - z <= 0:

                        # Residue calculation near the pole for a right propagating wave.
                        Res_guided_poles_TE += 2j * np.pi * step * IGA_int(beta_value_TE + step,
                                                                           nu_value, k1, k2, r_vect, r_s)

                    elif zs - z > 0:

                        # Residue calculation near the pole for a left propagating wave.
                        Res_guided_poles_TE += 2j * np.pi * step * IGA_int(beta_value_TE + step,
                                                                           nu_value, k1, k2, r_s, r_vect)

                    # print(Res_guided_poles_TE)
                    # print("\n")

                # TM modes-------------------

                # print(TM[k0_index][mu_value])
                beta_value_TM = TM[k0_index][mu_value]

                # Contributions from poles in [k0 + step, n_f * k0 - step]
                if beta_value_TM != 0:  # beta_value_min = k0 > 0!

                    # print(beta_value_TM)
                    # print("TM \n")

                    if zs - z <= 0:

                        # Residue calculation near the pole for a right propagating wave.
                        Res_guided_poles_TM += 2j * np.pi * step * IGA_int(beta_value_TM + step,
                                                                           nu_value, k1, k2, r_vect, r_s)

                    elif zs - z > 0:

                        # Residue calculation near the pole for a left propagating wave.
                        Res_guided_poles_TM += 2j * np.pi * step * IGA_int(beta_value_TM + step,
                                                                           nu_value, k1, k2, r_s, r_vect)

                    # print(Res_guided_poles_TM)
                    # print("\n")

            else:  # HE and EH modes

                # print("nu is not 0")

                EH_nu = EH[nu_value]
                HE_nu = HE[nu_value]

                # HE modes-------------------

                # print(HE_nu[k0_index][mu_value])
                beta_value_HE = HE_nu[k0_index][mu_value]

                # Contributions from poles in [k0 + step, n_f * k0 - step]            
                if beta_value_HE != 0:  # beta_value_min = k0 > 0!

                    # print(beta_value_HE)
                    # print("HE \n")

                    if zs - z <= 0:

                        # Residue calculation near the pole for a right propagating wave, with polarization = +nu.
                        Res_guided_poles_HE += 2j * np.pi * step * IGA_int(beta_value_HE + step,
                                                                           nu_value, k1, k2, r_vect, r_s)
                        # print(Res_guided_poles_HE)
                        # print("\n")

                        # Residue calculation near the pole for a right propagating wave, with polarization = -nu.
                        Res_guided_poles_HE += 2j * np.pi * step * IGA_int(beta_value_HE + step,
                                                                           -nu_value, k1, k2, r_vect, r_s)
                        # print(abs(Res_guided_poles_HE))
                        # print("\n")

                    elif zs - z > 0:

                        # Residue calculation near the pole for a left propagating wave, with polarization = +nu.
                        Res_guided_poles_HE += 2j * np.pi * step * IGA_int(beta_value_HE + step,
                                                                           nu_value, k1, k2, r_s, r_vect)
                        # print(Res_guided_poles_HE)
                        # print("\n")

                        # Residue calculation near the pole for a left propagating wave, with polarization = -nu.
                        Res_guided_poles_HE += 2j * np.pi * step * IGA_int(beta_value_HE + step,
                                                                           -nu_value, k1, k2, r_s, r_vect)
                        # print(abs(Res_guided_poles_HE))
                        # print("\n")

                elif (beta_value_HE == 0) and k0 <= 1:  # The fundamental mode has no cut-off frequency!

                    if zs - z <= 0:

                        # print("FLAG:", k0)
                        # print(step)
                        beta_value_HE = k0 + 1e-5

                        # Residue calculation near the pole for a right propagating wave, with polarization = +nu.
                        Res_guided_poles_HE += 2j * np.pi * step * IGA_int(beta_value_HE + step,
                                                                           nu_value, k1, k2, r_vect, r_s)
                        # print(Res_guided_poles_HE)
                        # print("\n")

                        # Residue calculation near the pole for a right propagating wave, with polarization = -nu.
                        Res_guided_poles_HE += 2j * np.pi * step * IGA_int(beta_value_HE + step,
                                                                           -nu_value, k1, k2, r_vect, r_s)
                        # print(Res_guided_poles_HE)
                        # print("\n")

                    elif zs - z > 0:

                        # print("FLAG:", k0)
                        # print(step)
                        beta_value_HE = k0 + 1e-5

                        # Residue calculation near the pole for a left propagating wave, with polarization = +nu.
                        Res_guided_poles_HE += 2j * np.pi * step * IGA_int(beta_value_HE + step,
                                                                           nu_value, k1, k2, r_s, r_vect)
                        # print(Res_guided_poles_HE)
                        # print("\n")

                        # Residue calculation near the pole for a left propagating wave, with polarization = -nu.
                        Res_guided_poles_HE += 2j * np.pi * step * IGA_int(beta_value_HE + step,
                                                                           -nu_value, k1, k2, r_s, r_vect)
                        # print(Res_guided_poles_HE)
                        # print("\n")

                # EH modes-------------------

                # print(EH_nu[k0_index][mu_value])
                beta_value_EH = EH_nu[k0_index][mu_value]

                # Contributions from poles in [k0 + step, n_f * k0 - step]
                if beta_value_EH != 0:  # beta_value_min = k0 > 0!

                    # print(beta_value_EH)
                    # print("EH \n")

                    if zs - z <= 0:

                        # Residue calculation near the pole for a right propagating wave, with polarization = +nu.
                        Res_guided_poles_EH += 2j * np.pi * step * IGA_int(beta_value_EH + step,
                                                                           nu_value, k1, k2, r_vect, r_s)
                        # print(Res_guided_poles_EH)
                        # print("\n")

                        # Residue calculation near the pole for a right propagating wave, with polarization = -nu.
                        Res_guided_poles_EH += 2j * np.pi * step * IGA_int(beta_value_EH + step,
                                                                           -nu_value, k1, k2, r_vect, r_s)
                        # print(Res_guided_poles_EH)
                        # print("\n")

                    elif zs - z > 0:

                        # Residue calculation near the pole for a left propagating wave, with polarization = +nu.
                        Res_guided_poles_EH += 2j * np.pi * step * IGA_int(beta_value_EH + step,
                                                                           nu_value, k1, k2, r_s, r_vect)
                        # print(Res_guided_poles_EH)
                        # print("\n")

                        # Residue calculation near the pole for a left propagating wave, with polarization = -nu.
                        Res_guided_poles_EH += 2j * np.pi * step * IGA_int(beta_value_EH + step,
                                                                           -nu_value, k1, k2, r_s, r_vect)
                        # print(Res_guided_poles_EH)
                        # print("\n")

    # print(5*"....")
    # print(Res_guided_poles_EH, "\n")
    # print(Res_guided_poles_HE, "\n")

    Res_guided_poles = Res_guided_poles_EH + Res_guided_poles_HE + Res_guided_poles_TE + Res_guided_poles_TM
    # print(Res_guided_poles)

    # if np.array_equal(r_vect, r_s):
    #
    #     return 1 / 2 * (Res_guided_poles + np.transpose(np.conjugate(Res_guided_poles)))

    if zs - z <= 0:

        return Res_guided_poles

    elif zs - z > 0:

        return np.transpose(Res_guided_poles)  # np.transpose(np.conjugate(Res_guided_poles))


#%% Miscellaneous

def scope_of_variables(global_dict=None):  # !!!

    print(global_dict["n_f"])


def plot_cmatrix(M):
    # M=np.array(Matrix)
    modules = np.abs(M)
    arguments = np.angle(M)

    for i in range(arguments.shape[0]):
        for j in range(arguments.shape[1]):
            if arguments[i][j] < 0:
                arguments[i][j] = 2 * pi - np.abs(arguments[i][j])
            if arguments[i][j] > 2 * pi:
                arguments[i][j] /= 2 * pi

    x, y = np.meshgrid(np.arange(M.shape[0]), np.arange(M.shape[1]))
    x = x.flatten()
    y = y.flatten()
    z = np.zeros(M.shape[0] * M.shape[1])

    cmap = LinearSegmentedColormap.from_list(
        'custom_cmap', ['b', 'r', 'w', 'c', 'b'], N=256)
    # cmap.set_over('r')
    # cmap.set_under('b')

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # on normalise entre 0 et 1
    colors = cmap(arguments.flatten(order="F") / (2 * pi))

    a = ax.bar3d(x, y, z, 1, 1, modules.flatten(order='F'), shade=True,
                 color=colors, cmap=cmap, norm=plt.Normalize(0, 2 * pi))

    ax.view_init(azim=20, elev=20)

    cbar = plt.colorbar(a, ticks=[0, pi / 2, pi, 3 * pi / 2, 2 * pi])
    cbar.set_ticklabels(['0', 'π/2', 'π', '3π/2', '2π'])
    cbar.set_label('Argument')

    plt.show()


def cartesian_to_cylindrical(x, y, z):  # -> Tuple of cylindrical coordinates.

    """
    This function performs a simple conversion from cartesian coordinates to cylindrical coordinates.
    ----------
    input:
        
        (x, y, z): Cartesian coordinates of a point.
    
    output:
        
        (r, phi, z): Cylindrical coordinates of a point.
        
    """

    r = np.sqrt(x ** 2 + y ** 2)  # Radius.

    if x >= 0:

        phi = asin(y / r)  # Angle.

    elif x < 0:

        phi = -asin(y / r) + np.pi  # Angle.

    elif x == 0 and y == 0:

        print("Undetermined angle!")
        phi = 0  # Angle.

    return (r, phi, z)


def cylindrical_to_cartesian_to(r, phi, z):  # -> Tuple of cartesian coordinates.

    """
    This function performs a simple conversion from cylindrical coordinates to cartesian coordinates.
    ----------
    input:

        (r, phi, z): Cylindrical coordinates of a point.

    output:

        (x, y, z): Cartesian coordinates of a point.

    """

    x = r * cos(phi)
    y = r * sin(phi)

    return (x, y, z)


#%% Analytical fields functions

# TODO: TM and EH modes

def fields_theoretical_HE(beta_val, f, nu, p, n_f, k_photon, r_vect, a=1):
    """
    Le Kien hybrid modes field expressions (from Erwan's thesis).
    -----------------------------
    beta_val > 0 : pole value
    nu > 0 : mode selector, azimuthal number
    f : propagation direction
    p : polarization direction
    n_f : fiber index of refraction
    k_photon : incident wave-number
    r_vect : Observation position of the field
    a: Fiber radius
    """

    k1 = n_f * k_photon  # wave-vector inside the fiber
    k2 = k_photon  # wave-vector outside the fiber

    # The factor 1j in front allows us to force python to choose the correct branch cut!
    Eta1 = a * np.emath.sqrt(k1 ** 2 - beta_val ** 2)
    # Eta2 = a * 1j * np.emath.sqrt(beta_val ** 2 - k2 ** 2)  # !!!
    gamm2 = a * np.emath.sqrt(beta_val ** 2 - k2 ** 2)

    # Observation vector
    rho, phi, z = r_vect  # cylindrical

    Jn_1 = jv(nu, Eta1 * a)
    Jnm1_1 = jv(nu - 1, Eta1 * a)
    Jnm2_1 = jv(nu - 2, Eta1 * a)
    Jnp1_1 = jv(nu + 1, Eta1 * a)
    Jnp2_1 = jv(nu + 2, Eta1 * a)

    JDn_1 = jvp(nu, Eta1 * a)

    Kn_2 = kv(nu, gamm2 * a)
    Knm1_2 = kv(nu - 1, gamm2 * a)
    Knp1_2 = kv(nu + 1, gamm2 * a)
    Knm2_2 = kv(nu - 2, gamm2 * a)
    Knp2_2 = kv(nu + 2, gamm2 * a)

    KDn_2 = kvp(nu, gamm2 * a)

    s = 1 / a * (1 / Eta1 ** 2 + 1 / gamm2 ** 2) / (JDn_1 / (Eta1 * Jn_1) + KDn_2 / (gamm2 * Kn_2))

    P1 = (gamm2 / Eta1 * Kn_2 / Jn_1) ** 2 * ((1 - nu * s) ** 2 * (Jnm1_1 ** 2 - Jnm2_1 * Jn_1)
                                              + (1 + nu * s) ** 2 * (Jnp1_1 ** 2 - Jnp2_1 * Jn_1)
                                              + 2 * (Eta1 / beta_val) ** 2 * (Jn_1 ** 2 - Jnm1_1 * Jnp1_1))

    P2 = ((1 - nu * s) ** 2 * (Knm2_2 * Kn_2 - Knm1_2 ** 2)
          + (1 + nu * s) ** 2 * (Knp2_2 * Kn_2 - Knp1_2 ** 2)
          + 2 * (gamm2 / beta_val) ** 2 * (Knm1_2 * Knp1_2 - Kn_2 ** 2))

    A = 1 / (a * np.sqrt(2 * np.pi)) * 1 / np.sqrt(n_f ** 2 * P1 + P2)

    if rho < a:

        # print("Inside the fiber")

        Er = 1j * A * gamm2 / Eta1 * Kn_2 / Jn_1 * (
                (1 - nu * s) * jv(nu - 1, Eta1 * rho) - (1 + nu * s) * jv(nu + 1, Eta1 * rho))
        E_phi = -p * A * gamm2 / Eta1 * Kn_2 / Jn_1 * (
                (1 - nu * s) * jv(nu - 1, Eta1 * rho) + (1 + nu * s) * jv(nu + 1, Eta1 * rho))
        Ez = 2 * f * A * gamm2 / beta_val * Kn_2 / Jn_1 * jv(nu, Eta1 * rho)

    else:

        # print("Outside the fiber")

        Er = 1j * A * ((1 - nu * s) * kv(nu - 1, gamm2 * rho) + (1 + nu * s) * kv(nu + 1, gamm2 * rho))
        E_phi = -p * A * ((1 - nu * s) * kv(nu - 1, gamm2 * rho) - (1 + nu * s) * kv(nu + 1, gamm2 * rho))
        Ez = 2 * f * A * gamm2 / beta_val * kv(nu, gamm2 * rho)

    return a * Er, a * E_phi, a * Ez


def fields_theoretical_TE(beta_val, n_f, k_photon, r_vect, a=1):
    """
    Le Kien TE modes field expressions (from Erwan's thesis).
    -----------------------------
    beta_val > 0 : pole value
    nu = 0 : mode selector, azimuthal number
    n_f : fiber index of refraction
    k_photon : incident wave-number
    r_vect : Observation position of the field
    a: Fiber radius
    """

    k1 = n_f * k_photon  # wave-vector inside the fiber
    k2 = k_photon  # wave-vector outside the fiber

    # The factor 1j in front allows us to force python to choose the correct branch cut!
    Eta1 = a * np.emath.sqrt(k1 ** 2 - beta_val ** 2)
    # Eta2 = a * 1j * np.emath.sqrt(beta_val ** 2 - k2 ** 2)  # !!!
    gamm2 = a * np.emath.sqrt(beta_val ** 2 - k2 ** 2)

    # Observation vector
    rho, phi, z = r_vect  # cylindrical

    J0 = jv(0, Eta1*a)
    J1 = jv(1, Eta1*a)
    J2 = jv(2, Eta1*a)

    K0 = kv(0, gamm2*a)
    K1 = kv(1, gamm2*a)
    K2 = kv(2, gamm2*a)

    C1 = (J1**2 - J0*J2)/(Eta1*J0)**2
    C2 = (K0*K2 - K1**2)/(gamm2*K0)**2

    A = 1/(a*gamm2*K0) * 1/np.sqrt(2*np.pi*(n_f**2*C1 + C2))

    if rho < a:

        # print("Inside the fiber")

        Er = 0
        E_phi = 1j * np.sqrt(2) * A * gamm2/Eta1 * K0/J0 * jv(1, Eta1*rho)
        Ez = 0

    else:

        # print("Outside the fiber")

        Er = 0
        E_phi = -1j * np.sqrt(2) * A * kv(1, gamm2*rho)
        Ez = 0

    return a*Er, a*E_phi, a*Ez
