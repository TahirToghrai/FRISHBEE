###################################################################################################
#                                                                                                 #
#                               Primordial Black Hole Evaporation                                 #
#                            Determination of DNeff for Dark Radiation                            #
#                             Considering Mass and Spin Distributions                             #
#                                                                                                 #
#         Authors: Andrew Cheek, Lucien Heurtier, Yuber F. Perez-Gonzalez, Jessica Turner         #
#                                   Based on: arXiv:2212.XXXXX                                    #
#                                                                                                 #
###################################################################################################


#======================================================#
#                                                      #
#                     Example script                   #  
#                                                      #
#======================================================#

import sys
import numpy as np
from odeintw import odeintw
import pandas as pd
from scipy import interpolate
import scipy.integrate as integrate
from scipy.integrate import quad, ode, solve_ivp, odeint
from scipy.optimize import root
from scipy.special import zeta
from scipy.special import kn
from scipy.special import gamma

#from numpy import sqrt, log, exp, log10, pi, logspace, linspace, seterr, append
from numpy import sqrt, log, exp, log10, pi, logspace, linspace, seterr, min, max, append
from numpy import loadtxt, zeros, floor, ceil, unique, sort, cbrt, concatenate, real, imag
from numpy import absolute, angle, array, savetxt

import BHProp as bh

from DNeff_Mono1 import FBEqs_Sol                         # Monochromatic Scenario
from DNeff_SpinMassDist1 import FBEqs_Sol as FBSol_SMD    # Mass and Spin Distributions

import time

#----------------------------------------#
#           Main Parameters              #
#----------------------------------------#

Mi   = 7.    # Peak mass in g at formation
asi  = 0.99  # Peak rotation factor
bi   = -3.   # Initial PBH fraction
sDR  = 0.0   # Spin of Dark Radiation

Dic_sDR = {0.:'scl', 0.5:'fer', 1.:'vec', 2.:'gra'}

sig_M = 1.0 # Width of the distribution
alpha = 2.5 # Alpha parameter -> used for Power law scenario
sig_a = 0.1  # Paramètre de la distribution de spin

# Fractions multimodales (calculées dans Sec. 2)
W_LN = 1.65e6    # g
W_MP = 3.98e5    # g
W_CC = 3.17e5    # g
W_PL = 29.9      # g
W_total = W_LN + W_MP + W_CC + W_PL

alpha_LN = W_LN / W_total  # ≈ 0.6974
alpha_MP = W_MP / W_total  # ≈ 0.1684
alpha_CC = W_CC / W_total  # ≈ 0.1342
alpha_PL = W_PL / W_total  # ≈ 1.26e-5

print(f"alpha_LN = {alpha_LN:.4f} ({100*alpha_LN:.2f}%)")
print(f"alpha_MP = {alpha_MP:.4f} ({100*alpha_MP:.2f}%)")
print(f"alpha_CC = {alpha_CC:.4f} ({100*alpha_CC:.2f}%)")
print(f"alpha_PL = {alpha_PL:.6f} ({100*alpha_PL:.5f}%)")

# Dictionnaire des distributions de masse et de spin et leurs paramètres
distribution_params = {
    # Combinaisons masse+spin
    0: {
        "name": "Log-Normal + Gaussian",
        "mass_pars": sig_M,          # Paramètre de masse
        "spin_pars": sig_a,           # Paramètre de spin
        "mass_type": "Log-Normal",
        "spin_type": "Gaussian"
    },
    1: {
        "name": "Power Law + Gaussian",
        "mass_pars": [sig_M, alpha], # Paramètres de masse
        "spin_pars": sig_a,           # Paramètre de spin
        "mass_type": "Power Law",
        "spin_type": "Gaussian"
    },
    2: {
        "name": "Critical Collapse + Gaussian",
        "mass_pars": None,            # Aucun paramètre
        "spin_pars": sig_a,
        "mass_type": "Critical Collapse",
        "spin_type": "Gaussian"
    },
    3: {
        "name": "Metric Preheating + Gaussian",
        "mass_pars": None,
        "spin_pars": sig_a,
        "mass_type": "Metric Preheating",
        "spin_type": "Gaussian"
    },
    4: {
        "name": "Multimodal + Gaussian",
        "mass_pars": [sig_M, alpha], # Paramètres de masse
        "spin_pars": sig_a,
        "mass_type": "Multimodal",
        "spin_type": "Gaussian"
    },
    # Ajoutez ici les combinaisons avec spin Merger si asi <= 0.94
    5: {
        "name": "Log-Normal + Mergers",
        "mass_pars": sig_M,
        "spin_pars": None,            # Aucun paramètre pour Merger
        "mass_type": "Log-Normal",
        "spin_type": "Mergers"
    },
    6: {
        "name": "Power Law + Mergers",
        "mass_pars": [sig_M, alpha],
        "spin_pars": None,            # Aucun paramètre pour Merger
        "mass_type": "Power Law",
        "spin_type": "Mergers"
    },
    7: {
        "name": "Critical Collapse + Mergers",
        "mass_pars": None,
        "spin_pars": None,            # Aucun paramètre pour Merger
        "mass_type": "Critical Collapse",
        "spin_type": "Mergers"
    },
    8: {
        "name": "Metric Preheating + Mergers",
        "mass_pars": None,
        "spin_pars": None,            # Aucun paramètre pour Merger
        "mass_type": "Metric Preheating",
        "spin_type": "Mergers"
    },
    9: {
        "name": "Multimodal + Mergers",
        "mass_pars": [sig_M, alpha],
        "spin_pars": None,            # Aucun paramètre pour Merger
        "mass_type": "Multimodal",
        "spin_type": "Mergers"
    }
}

#----------------------------------------#
#       Sortie Terminal pour sDR=0.0    #
#----------------------------------------#

print("\n=== Results for different types of mass and spin distributions ===\n")
print(f"\n--- sDR = {sDR} ({Dic_sDR[sDR]}) ---")

# Solution monochromatique (référence)
SolDR_m = FBEqs_Sol(Mi, asi, bi, sDR)
xm, tm, MBHm, astm, Radm, PBHm, TUnm, DRadm = SolDR_m.Solt()

#Monochromatic
rDR_rRad_m = (DRadm[-1]/(Radm[-1]))

EV_EQ_m = (bh.gstar(TUnm[-1])/bh.gstar(0.75e-9)) * (bh.gstarS(0.75e-9)/bh.gstarS(TUnm[-1]))**(4./3.)

DNEff_m = ((8./7.)*(4./11.)**(-4./3.) + 3.045) * rDR_rRad_m * EV_EQ_m

print(f"(Monochromatic), sDR={sDR}: 10**Mi = {10**Mi}, DNeff_mono = {DNEff_m}")

# Boucle sur les distributions de masse et de spin
for typ, params in distribution_params.items():
    typ_SD = typ // 5  # 0 ou 1
    typ_MD = typ % 5   # 0 à 4

    # Vérification de la cohérence spin pour les distributions Merger
    # Si asi est compatible avec Merger, on ignore Gaussian (typ_SD=0)
    if 0.4 <= asi <= 0.94 and typ_SD == 0:
        continue  # Skip Gaussian
# Si asi est hors limites pour Merger, on ignore Merger
    elif typ_SD == 1 and (asi < 0.4 or asi > 0.94):
        continue

    # Récupération des paramètres
    pars_MD = params["mass_pars"]
    pars_SD = params["spin_pars"]
    name = params["name"]  # Nom complet (crucial pour les légendes)

    # Construction des arguments pour FBSol_SMD
    typ_combined = [typ_MD, typ_SD]  # typ//5 donne le typ_MD (0-4), typ_SD est déduit
    pars_SMD = [pars_MD, pars_SD]
    
    # Solution avec distribution de masse et spin
    SolDR = FBSol_SMD(Mi, asi, bi, typ_combined, pars_SMD, sDR)
    x, t, Rad, PBH, TUn, DRad = SolDR.Solt()
    
    # Calcul des grandeurs pour les plots
    rDR_rRad = (DRad[-1] / Rad[-1])
    EV_EQ = (bh.gstar(TUn[-1])/bh.gstar(0.75e-9)) * (bh.gstarS(0.75e-9)/bh.gstarS(TUn[-1]))**(4./3.)
    DNEff = ((8./7.)*(4./11.)**(-4./3.) + 3.045) * rDR_rRad * EV_EQ

    print(f"Type {typ} ({name}), sDR={sDR}: 10**Mi = {10**Mi}, DNeff = {DNEff}, DNeff_mono = {DNEff_m}, Ratio = DNeff/DNeff_mono = {DNEff/DNEff_m}, Diff = 100.*(DNEff-DNEff_m)/  DNEff_m % = {100.*(DNEff-DNEff_m)/DNEff_m} %")
