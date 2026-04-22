###################################################################################################
#                                                                                                 #
#                               Primordial Black Hole Evaporation                                 #
#                            Determination of DNeff for Dark Radiation                            #
#                                 Considering Mass Distributions                                  #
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
import matplotlib.pyplot as plt
import scipy.integrate as integrate
from scipy.integrate import quad, ode, solve_ivp, odeint
from scipy.optimize import root
from scipy.special import zeta
from scipy.special import kn

from numpy import sqrt, log, exp, log10, pi, logspace, linspace, seterr, append
#from numpy import sqrt, log, exp, log10, pi, logspace, linspace, seterr, min, max, append
from numpy import loadtxt, zeros, floor, ceil, unique, sort, cbrt, concatenate, real, imag
from numpy import absolute, angle, array, savetxt

import BHProp as bh

from DNeff_Mono1 import FBEqs_Sol                    # Monochromatic Scenario
from DNeff_MassDist1 import FBEqs_Sol as FBSol_MD    # Mass Distributions

import time

def prepare_for_eps_export(fig):
    """Version robuste pour préparer l'export EPS"""
    from matplotlib.legend import Legend  # Import explicite de la classe
    
    for obj in fig.findobj():
        # Force l'opacité
        if hasattr(obj, 'set_alpha'):
            obj.set_alpha(1.0)
        
        # Convertit RGBA en RGB
        for color_attr in ['facecolor', 'edgecolor']:
            if hasattr(obj, f'get_{color_attr}'):
                color = getattr(obj, f'get_{color_attr}')()
                if len(color) > 3:  # Si format RGBA
                    getattr(obj, f'set_{color_attr}')(color[:3])
    
    # Nouvelle méthode compatible pour les légendes
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is not None:
            frame = legend.get_frame()
            frame.set_facecolor('white')
            frame.set_edgecolor('black')
            frame.set_alpha(1.0)

def check_export_compatibility(fig):
    """Vérifie que la figure est prête pour l'export EPS"""
    from matplotlib.legend import Legend
    
    for obj in fig.findobj():
        if isinstance(obj, Legend):
            assert obj.get_frame().get_alpha() == 1.0
    print("Vérification EPS réussie !")

#----------------------------------------#
#           Main Parameters              #
#----------------------------------------#

Mi = 7.   # Peak mass in g at formation
asi = 0.0   # PBH initial rotation a_star factor
bi = -3.   # Initial PBH fraction
sDR = 2.0  # Spin of Dark Radiation

Dic_sDR = {0.:'scl', 0.5:'fer', 1.:'vec', 2.:'gra'}

sig = 1.0 
alpha = 1.25
gamma = 1.5  # ← Choisis une valeur initiale pour gamma (largeur de la log-Lorentzienne)
# Dictionnaire des types de distributions et leurs paramètres
distribution_params = {
    0: {"name": "Log-Normal", "pars": sig},          # typ=0: Log-Normal (sigma=1.0)
    1: {"name": "Power Law", "pars": [sig, alpha]},    # typ=1: Power Law (sigma=1.0, alpha=1.25)
    2: {"name": "Critical Collapse", "pars": None},  # typ=2: Critical Collapse (pas de paramètre)
    3: {"name": "Metric Preheating", "pars": None},  # typ=3: Metric Preheating (pas de paramètre)
    4: {"name": "Normalized Log-Lorentzian", "pars": gamma}       # typ=4: Log-Lorentzian (gamma=1.5)
}

# Couleurs pour les courbes
colors = ['#009C3B', '#FF5733', '#5D9CF3', '#66023C', '#FFC300']

# Création des figures
fig, ax = plt.subplots(2, 2, figsize=(15., 10.))

# Solution monochromatique (référence)
SolDR_m = FBEqs_Sol(Mi, asi, bi, sDR)
xm, tm, MBHm, astm, Radm, PBHm, TUnm, DRadm = SolDR_m.Solt()
wm = -1. + (1/3.)*(3*10**(-3*xm)*PBHm + 4*10**(-4*xm)*Radm)/(10**(-3*xm)*PBHm + 10**(-4*xm)*Radm)

# Calcul de DNeff pour la solution monochromatique
rDR_rRad_m = (DRadm[-1] / Radm[-1])
EV_EQ_m = (bh.gstar(TUnm[-1])/bh.gstar(0.75e-9)) * (bh.gstarS(0.75e-9)/bh.gstarS(TUnm[-1]))**(4./3.)
DNEff_m = ((8./7.)*(4./11.)**(-4./3.) + 3.045) * rDR_rRad_m * EV_EQ_m

# Boucle sur tous les types de distributions
for typ, params in distribution_params.items():
    pars_MD = params["pars"]
    name = params["name"]
    color = colors[typ]

    # Solution avec distribution de masse
    SolDR = FBSol_MD(Mi, bi, typ, pars_MD, sDR)
    x, t, Rad, PBH, TUn, DRad = SolDR.Solt()

    # Calcul des grandeurs pour les plots
    w = -1. + (1/3.)*(3*10**(-3*x)*PBH + 4*10**(-4*x)*Rad)/(10**(-3*x)*PBH + 10**(-4*x)*Rad)
    rDR_rRad = (DRad[-1] / Rad[-1])
    EV_EQ = (bh.gstar(TUn[-1])/bh.gstar(0.75e-9)) * (bh.gstarS(0.75e-9)/bh.gstarS(TUn[-1]))**(4./3.)
    DNEff = ((8./7.)*(4./11.)**(-4./3.) + 3.045) * rDR_rRad * EV_EQ

    #print(10**Mi, DNEff, DNEff_m)
    
    #print("DNeff/DNeff_mono = {}, Diff = {} %".format(DNEff/DNEff_m, 100.*(DNEff-DNEff_m)/DNEff_m))
    print(f"Type {typ} ({name}), sDR={sDR}: 10**Mi = {10**Mi}, DNeff = {DNEff}, DNeff_mono = {DNEff_m}, Ratio = DNeff/DNeff_mono = {DNEff/DNEff_m}, Diff = 100.*(DNEff-DNEff_m)/DNEff_m % = {100.*(DNEff-DNEff_m)/DNEff_m} %")

    # Tracé des courbes
    ax[0, 0].plot(x, w, color=color, label=f'{name}', lw = 2)
    ax[0, 1].plot(x, 10**-x*Rad, color=color, label=f'R ({name})', lw = 2)
    ax[0, 1].plot(x, PBH, color=color, linestyle='--', label=f'PBH ({name})', lw = 2)
    ax[1, 0].plot(x, TUn, color=color, label=f'{name}', lw = 2)
    ax[1, 1].plot(x, DRad/Rad, color=color, label=f'{name}', lw = 2, zorder=10)

# Ajout de la solution monochromatique pour comparaison
ax[0, 0].plot(xm, wm, color='black', linestyle=':', label='Mono', lw = 2)
ax[0, 1].plot(xm, 10**-xm*Radm, color='black', linestyle=':', label='R-Mono', lw = 2)
ax[0, 1].plot(xm, PBHm, color='red', linestyle=':' , label='PBH-Mono', lw = 2)
ax[1, 0].plot(xm, TUnm, color='black', linestyle=':', label='Mono', lw = 2)
ax[1, 1].plot(xm, DRadm/Radm, color='black', linestyle=':', label='Mono', lw = 2)

# Configuration des graphiques
ax[0, 0].set_ylim(0., 0.35)
#ax[0, 0].set_title(f"spin DR = {sDR}, M_c = 10$^${Mi}~$\mathrm{{g}}$,\ a$_\star$={asi}")
ax[0, 0].set_title(f"spin DR = {sDR}(Graviton), " r"$M_c = 10^{" + f"{Mi}" + r"}\, \mathrm{g}$, "r"$a_\star = " +f"{asi}$")
ax[0, 0].set_xlabel(r"$\log(a)$")
ax[0, 0].set_ylabel(r"$\omega$")
ax[0, 0].legend(loc="upper center", bbox_to_anchor=(0.45, 1.0), fontsize="small")

ax[0, 1].set_yscale('log')
ax[0, 1].set_xlabel(r"$\log(a)$")
ax[0, 1].set_ylabel(r"$\rho_{i} a^4$")
ax[0, 1].legend(loc="upper center", ncol=3, columnspacing=0.9, bbox_to_anchor=(0.5, 1.265), fontsize="small", framealpha=1.0, frameon=True, facecolor='white',
    edgecolor='black')

ax[1, 0].set_ylabel(r"$T_{\rm plasma}$ [GeV]")
ax[1, 0].set_xlabel(r"$\log(a)$")
ax[1, 0].set_yscale('log')
ax[1, 0].legend(loc="lower left", fontsize="small")

ax[1, 1].set_ylim(1.e-4, 1.e1)
ax[1, 1].set_ylabel(r"$n_\chi/n_\gamma^{\rm in}$")
ax[1, 1].set_xlabel(r"$\log(a)$")
ax[1, 1].set_yscale('log')
ax[1, 1].legend(loc="upper left", fontsize="small")


prepare_for_eps_export(fig)
check_export_compatibility(fig)  # Optionnel
plt.savefig("ex_DNeff_MassDist1_sDR=2.0_.eps", format='eps', dpi=1200, bbox_inches='tight', facecolor='white')
plt.show()
