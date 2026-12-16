#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 23 15:11:32 2024

This code is used to calculate the guided poles for a range of k0, 
then write the text files containing the beta values for each mode at a given k0.

@author: juliette
"""

#%% import libraries
import matplotlib.pyplot as plt
import numpy as np
import scipy
import cmath
# from math import pi, sin  # ,cos
# import cplot
# import pprint
import csv
import sys

from scipy.special import jv, hankel1, jvp, h1vp


#%%

# %% Fiber equation

def WR(nu, beta, eta1_norm, eta2_norm, k1_norm, k2_norm, a=1):  # -> Scalar complex function.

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


# Pole classification better algorithm


def pole_determination(k0, nu_list, Line_beta, search_step: float, n_f: float, a: int = 1):
    """
    nu_list = list of modes to evaluate.
    Line_beta = Segment of the real axis used for guided pole determination [k0 - n_f * k0].
    ----------
    This function returns a list of lists. 
    Each list contains the pole values for a given nu_mode and a given k0 value.
    """

    beta_pole = []  # List of poles for every nu_mode.
    pole_index = []  # Index in which a pole is found on the considered axis.

    # For every mode value calculate the poles on the [k0 - n_f * k0] segment

    k1 = n_f * k0 * a  # Wave-number inside the fiber.
    k2 = k0 * a  # Wave-number inside the fiber.

    # Parse through the modes to evaluate.
    for nu_value in nu_list:

        beta_pole.append([])  # Add an empty list of pole values for the given nu_mode.
        pole_index.append([])  # Add an empty list of pole locations for the given nu_mode.

        result = []

        # number_of_poles = 0

        # Pole determination
        for ind, beta in enumerate(Line_beta):
            Eta1 = cmath.sqrt(k1 ** 2 - beta ** 2)  # Propagation direction inside the fiber (real).
            Eta2 = 1j * a * cmath.sqrt(beta ** 2 - k2 ** 2)  # Propagation direction outside the fiber (imaginary).

            result.append(WR(nu_value, beta, Eta1, Eta2, k1, k2))  # Calculate fiber equation.

        # result_l = np.log(result)
        # result_dl = np.gradient(result_l)

        zoom_search_step = 1e-8

        for index in range(len(result) - 1):

            # first rough pole search

            # We want to locate the points on which WR changes sign

            if result[index] < 0 < result[index + 1]:  # TE and EH modes

                # pole_index.append(index) -> Add pole location to the list.

                # print(index)
                # print(Line_beta[index])
                # print(Line_beta[index-1], "-", Line_beta[index+1])

                # beta_pole[-1].append(Line_beta[index]) # Add pole value to the list.

                # Zoom around pole
                # print("zoom1")
                zoom_line_beta = np.arange(Line_beta[index - 1], Line_beta[index + 1], zoom_search_step)
                # print(zoom_line_beta)

                zoom_result = []

                # Finer pole_search
                for ind_zoom, beta_zoom in enumerate(zoom_line_beta):
                    Eta1 = cmath.sqrt(k1 ** 2 - beta_zoom ** 2)  # Propagation direction inside the fiber (real).
                    Eta2 = 1j * a * cmath.sqrt(
                        beta_zoom ** 2 - k2 ** 2)  # Propagation direction outside the fiber (imaginary).

                    zoom_result.append(WR(nu_value, beta_zoom, Eta1, Eta2, k1, k2))  # Calculate fiber equation.

                # figure
                # plt.figure()
                # plt.plot(zoom_line_beta, zoom_result, label=r"$W_R$", linestyle='', marker=',')
                # plt.title("zoom mode = %s" % nu_value)
                # plt.legend(loc="upper left")
                # plt.xlabel(r'$\beta$')

                for ind_zoom in range(len(zoom_result) - 1):

                    # Finer pole search
                    # We want to locate the points on which WR changes sign

                    if zoom_result[ind_zoom] < 0 < zoom_result[ind_zoom + 1]:  # TE and EH modes

                        # print("Finer result TE/EH: ", zoom_line_beta[ind_zoom])
                        beta_pole[-1].append(zoom_line_beta[ind_zoom])  # Add pole value to the list.

            if result[index] > 0 > result[index + 1]:  # TM and HE modes

                pole_index.append(index)  # Add pole location to the list.

                # print(index)
                # print(Line_beta[index])
                # print(Line_beta[index-1], "-", Line_beta[index+1])

                # beta_pole[-1].append(Line_beta[index]) # Add pole value to the list.

                # Zoom around pole
                # print("zoom1")
                zoom_line_beta = np.arange(Line_beta[index - 1], Line_beta[index + 1], zoom_search_step)
                # print(zoom_line_beta)

                zoom_result = []

                # Finer pole_search
                for ind_zoom, beta_zoom in enumerate(zoom_line_beta):
                    Eta1 = cmath.sqrt(k1 ** 2 - beta_zoom ** 2)  # Propagation direction inside the fiber (real).
                    Eta2 = 1j * a * cmath.sqrt(
                        beta_zoom ** 2 - k2 ** 2)  # Propagation direction outside the fiber (imaginary).

                    zoom_result.append(WR(nu_value, beta_zoom, Eta1, Eta2, k1, k2))  # Calculate fiber equation.

                # figure
                # plt.figure()
                # plt.plot(zoom_line_beta, zoom_result, label=r"$W_R$", linestyle='', marker=',')
                # plt.title("zoom mode = %s" % nu_value)
                # plt.legend(loc="upper left")
                # plt.xlabel(r'$\beta$')

                for ind_zoom in range(len(zoom_result) - 1):

                    # Finer pole search
                    # We want to locate the points on which WR changes sign

                    if zoom_result[ind_zoom] > 0 > zoom_result[ind_zoom + 1]:  # TM and HE modes

                        # print("Finer result TM/HE: ", zoom_line_beta[ind_zoom])
                        beta_pole[-1].append(zoom_line_beta[ind_zoom])  # Add pole value to the list.

        # number_of_poles = len(beta_pole[-1])
        # print("Number of poles mode = {}: ".format(nu_value), number_of_poles, "\n")

    return beta_pole


def pole_classification(beta_pole, k0, lamb_index, TE, TM, HE, EH, n_f, a=1):
    """
    
    This function fills the global matrices TE, TM, HE and EH, 
    they need to be defined outside the function.
    The mode classification should be performed once and then these matrices will be read 
    for the residue calculations, there is no need to recalculate the pole values every time.
    ----------
    beta_pole : list of lists. 
    Each list contains the pole values for a given nu_mode and a given k0 value.
    
    """
    k1 = n_f * k0 * a  # Wave-number inside the fiber.
    k2 = k0 * a  # Wave-number inside the fiber.

    for nu_value, element in enumerate(beta_pole):

        # print("azimuthal parameter: ", nu_value)
        N_poles = len(element)
        # print("Number of poles = {}: ".format(nu_value), N_poles, "\n")

        if N_poles != 0:

            mu_value_TE = 0
            mu_value_TM = 0
            mu_value_HE = 0
            mu_value_EH = 0

            for pole in element:

                # print("pole: ", pole)

                Eta1 = a * np.emath.sqrt(k1 ** 2 - pole ** 2)
                Eta2 = a * 1j * np.emath.sqrt(pole ** 2 - k2 ** 2)

                # Bessel functions
                J1 = scipy.special.jv(nu_value, Eta1)
                H2 = scipy.special.hankel1(nu_value, Eta2)
                # K2 = scipy.special.kv(nu_value, -1j*Eta2)

                # Derivatives of the Bessel functions
                JD1 = scipy.special.jvp(nu_value, Eta1)
                HD2 = scipy.special.h1vp(nu_value, Eta2)
                # KD2 = scipy.special.kvp(nu_value, -1j*Eta2)

                if nu_value == 0:  # TE or TM modes.

                    # print("nu_value is 0 ! ")
                    if abs(JD1 / (Eta1 * J1) - HD2 / (Eta2 * H2)) < abs(
                            k1 ** 2 * JD1 / (Eta1 * J1) - k2 ** 2 * HD2 / (Eta2 * H2)):

                        # print("TE mode")
                        # type_of_mode = "TE"
                        TE[lamb_index][mu_value_TE] = pole
                        mu_value_TE = mu_value_TE + 1

                    elif abs(JD1 / (Eta1 * J1) - HD2 / (Eta2 * H2)) > abs(
                            k1 ** 2 * JD1 / (Eta1 * J1) - k2 ** 2 * HD2 / (Eta2 * H2)):

                        # print("TM mode")
                        # type_of_mode = "TM"
                        TM[lamb_index][mu_value_TM] = pole
                        mu_value_TM = mu_value_TM + 1

                else:  # HE or EH modes.

                    # print("nu_value not 0 ! ")
                    root1 = np.sqrt((1 - n_f ** 2) ** 2 / (4 * n_f ** 4) * (HD2 / (Eta2 * H2)) ** 2
                                    + (nu_value * pole / (a * k1)) ** 2 * (1 / Eta1 ** 2 - 1 / Eta2 ** 2) ** 2)
                    # print(abs(root1))
                    term1 = JD1 / (Eta1 * J1) - (1 + n_f ** 2) / (2 * n_f ** 2) * HD2 / (Eta2 * H2)
                    # print(abs(term1))

                    if abs(term1 - root1) > abs(term1 + root1):

                        # print("HE mode")
                        # type_of_mode = "HE"
                        HE[nu_value][lamb_index][mu_value_HE] = pole
                        mu_value_HE = mu_value_HE + 1

                    elif abs(term1 - root1) < abs(term1 + root1):

                        # print("EH mode")
                        # type_of_mode = "EH"
                        EH[nu_value][lamb_index][mu_value_EH] = pole
                        mu_value_EH = mu_value_EH + 1

                HE[nu_value][lamb_index][::-1].sort()  # Sort mode values from greatest to least.
                EH[nu_value][lamb_index][::-1].sort()  # Sort mode values from greatest to least.

                TE[lamb_index][::-1].sort()  # Sort mode values from greatest to least.
                TM[lamb_index][::-1].sort()  # Sort mode values from greatest to least.

    return TE, TM, HE, EH


# %% Simulation

if __name__ == "__main__":

    file_cond = 0
    plot_cond = 1

    # Nano-fiber and environment parameter definition.

    n_f = 1.45  # Index of refraction nano-fiber.
    n_env = 1  # Index of refraction environment.
    eps_0 = 1

    a = 1  # Nano-fiber radius.

    # Wavelength variation.
    # k0_list =  np.array([n/25 for n in range(25, 251)])
    k0_list = np.array([n / 50 for n in range(50, 501)])
    lamb0_list = 2 * np.pi / k0_list
    # print(len(lamb0_list))

    V = k0_list * a * np.sqrt(n_f ** 2 - n_f)  # V parameter per wavelength.
    V_2 = k0_list * n_f * a * np.sqrt(2 * (n_f ** 2 - n_f))  # V parameter per wavelength.

    TE = np.zeros((len(lamb0_list), int(max(V) // 2)))  # TE global matrix.
    TM = np.zeros((len(lamb0_list), int(max(V) // 2)))  # TE global matrix.

    nu = [0, 1, 2, 3, 4, 5, 6]  # Mode list for truncated summation.

    EH = [np.zeros((len(lamb0_list), int(max(V) // 2))) for nu_value in range(len(nu))]  # EH global matrices.
    HE = [np.zeros((len(lamb0_list), int(max(V) // 2))) for nu_value in range(len(nu))]  # HE global matrices.

    # Wavelength parsing.

    from time import time

    time_start = time()

    for lamb_index, lamb0 in enumerate(lamb0_list):

        k0 = k0_list[lamb_index]  # Wave-vector.
        k2 = k0  # Wave-vector outside the fiber.
        k1 = n_f * k0  # Wave-vector inside the fiber.

        # print("k0: ", k0)
        # print("abcise: ", lamb0/d)
        # print(k1, k2)

        # Segment [k0 - n_f * k0] definition.
        step = 1e-4  # Resolution step.
        Line_beta = np.arange(k0 + step, n_f * k0 - step, step)  # Segment.

        # print(Line_beta, "\n")

        pole_list = pole_determination(k0, nu, Line_beta, step, n_f)  # List of lists.
        pole_classification(pole_list, k0, lamb_index, TE, TM, HE, EH, n_f)  # Global mode matrices fill-up.

    time_end = time()

    hours, rem = divmod(time_end - time_start, 3600)
    minutes, seconds = divmod(rem, 60)

    print("Total time =  {} seconds or {} minutes".format(seconds, minutes))

else:

    file_cond = 0
    plot_cond = 0

# %% Plot

if plot_cond == 1:

    plt.figure()
    labels = []

    for mu_value in range(int(max(V) // 2) - 1):

        plt.plot(k0_list * a, np.divide(TE.T[mu_value], k0_list), linestyle="", marker=".")
        labels.append("$TE_{0 %s}$" % (mu_value + 1))
        plt.plot(k0_list * a, np.divide(TM.T[mu_value], k0_list), linestyle="", marker=".")
        labels.append("$TM_{0%s}$" % (mu_value + 1))

        for nu_value in range(1, 4):
            plt.plot(k0_list * a, np.divide(HE[nu_value].T[mu_value], k0_list), linestyle="", marker="+")
            labels.append("$HE_{%s %s}$" % (nu_value, mu_value + 1))
            plt.plot(k0_list * a, np.divide(EH[nu_value].T[mu_value], k0_list), linestyle="", marker="x")
            labels.append("$EH_{%s %s}$" % (nu_value, mu_value + 1))

    plt.xlabel(r"$k_0 a$")
    plt.ylabel(r"$\beta / k_0$")
    plt.title("Guided modes of the nano-fiber.")
    plt.legend(labels)
    ax = plt.gca()
    ax.set_ylim([1, 1.5])

# %% File

if file_cond == 1:

    sys.path.insert(0, '/home/juliette/Documents/Tesis/Analytical_Green_tensor/Guided_poles')

    # TE file
    with open('TE.csv', 'w') as f:
        # create the csv writer
        writer = csv.writer(f)

        # write a row to the csv file
        writer.writerow(k0_list)

        for k0_index, k0 in enumerate(k0_list):
            # print(k0_index)

            row = TE[k0_index]
            # print(type(row))

            writer.writerow(row)

    # TM file
    with open('TM.csv', 'w') as f:
        # create the csv writer
        writer = csv.writer(f)

        # write a row to the csv file
        writer.writerow(k0_list)

        for k0_index, k0 in enumerate(k0_list):
            # print(k0_index)

            row = TM[k0_index]
            # print(type(row))

            writer.writerow(row)

    for nu_value in nu:

        # print(nu_value)

        if nu_value != 0:

            # HE files
            with open('HE/HE{}.csv'.format(nu_value), 'w') as f:

                # create the csv writer
                writer = csv.writer(f)

                # write a row to the csv file
                writer.writerow(k0_list)

                for k0_index, k0 in enumerate(k0_list):
                    # print(k0_index)

                    row = HE[nu_value][k0_index]
                    # print(type(row))

                    writer.writerow(row)

            # EH files
            with open('EH/EH{}.csv'.format(nu_value), 'w') as f:

                # create the csv writer
                writer = csv.writer(f)

                # write a row to the csv file
                writer.writerow(k0_list)

                for k0_index, k0 in enumerate(k0_list):
                    # print(k0_index)

                    row = EH[nu_value][k0_index]
                    # print(type(row))

                    writer.writerow(row)

    f.close()
