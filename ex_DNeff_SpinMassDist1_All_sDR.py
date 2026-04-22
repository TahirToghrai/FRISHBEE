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
import matplotlib.pyplot as plt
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
from DNeff_SpinMassDist3 import FBEqs_Sol as FBSol_SMD    # Mass and Spin Distributions

import time

def prepare_for_eps_export(fig):
    """Vérifie que la figure est prête pour l'export (EPS ou PDF)"""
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
    """Vérifie que la figure est prête pour l'export (EPS ou PDF)"""
    from matplotlib.legend import Legend
    
    for obj in fig.findobj():
        if isinstance(obj, Legend):
            assert obj.get_frame().get_alpha() == 1.0
    print("Vérification PDF réussie !")
#----------------------------------------#
#           Main Parameters              #
#----------------------------------------#

Mi   = 7.    # Peak mass in g at formation
asi  = 0.99  # Peak rotation factor
bi   = -3.   # Initial PBH fraction
sDR_fig = 2.0  # Spin of Dark Radiation for figures
sDR_values = [0.0, 0.5, 1.0, 2.0]  # All sDR values for terminal output


Dic_sDR = {0.:'scl', 0.5:'fer', 1.:'vec', 2.:'gra'}

sig_M = 1.0 # Width of the distribution
alpha = 2.5 # Alpha parameter -> used for Power law scenario
#typ_SD = 0   # Type de distribution de spin (0: Gaussienne, 1: Mergers)
sig_a = 0.1  # Paramètre de la distribution de spin
#pars_SD = sig_a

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
# Couleurs pour les courbes
colors = ['#009C3B', '#FF5733', '#5D9CF3', '#66023C', '#FFC300']

# Dictionnaire pour stocker les résultats
results = {
    'mono': {},      # Pour stocker les résultats monochromatiques
    'dist': {}       # Pour stocker les résultats par distribution
}

#----------------------------------------#
#       Sortie Terminal pour tous sDR    #
#----------------------------------------#

print("\n=== Results for different sDR values ===\n")

for sDR in sDR_values:
    print(f"\n--- sDR = {sDR} ({Dic_sDR[sDR]}) ---")
    
    # Solution monochromatique
    SolDR_m = FBEqs_Sol(Mi, asi, bi, sDR)
    xm, tm, MBHm, astm, Radm, PBHm, TUnm, DRadm = SolDR_m.Solt()
    
    # Calculate DNeff for monochromatic case
    rDR_rRad_m = (DRadm[-1]/(Radm[-1]))
    EV_EQ_m = (bh.gstar(TUnm[-1])/bh.gstar(0.75e-9)) * (bh.gstarS(0.75e-9)/bh.gstarS(TUnm[-1]))**(4./3.)
    DNEff_m = ((8./7.)*(4./11.)**(-4./3.) + 3.045) * rDR_rRad_m * EV_EQ_m
    
    print(f"(Monochromatic), sDR={sDR}: 10**Mi = {10**Mi}, DNeff_mono = {DNEff_m}")
    
    # Stocker les résultats pour sDR_fig
    if sDR == sDR_fig:
        results['mono'][sDR] = (xm, tm, MBHm, astm, Radm, PBHm, TUnm, DRadm)

    # Initialiser le dictionnaire pour cette valeur de sDR
    if sDR not in results['dist']:
        results['dist'][sDR] = {}

    # Boucle sur les distributions de masse et de spin
    for typ, params in distribution_params.items():
        typ_SD = typ // 5  # 0 ou 1
        typ_MD = typ % 5    # 0 à 4

        # Vérification de la cohérence spin pour les distributions Merger
        if 0.4 <= asi <= 0.94 and typ_SD == 0:
            continue  # Skip Gaussian si asi compatible avec Merger
        elif typ_SD == 1 and (asi < 0.4 or asi > 0.94):
            continue  # Skip Merger si asi hors limites
         
        # Récupération des paramètres
        pars_MD = params["mass_pars"]
        pars_SD = params["spin_pars"]
        name = params["name"]
        color = colors[typ_MD]

        # Construction des arguments pour FBSol_SMD
        typ_combined = [typ_MD, typ_SD]
        pars_SMD = [pars_MD, pars_SD]
        
        # Solution avec distribution de masse et spin
        SolDR = FBSol_SMD(Mi, asi, bi, typ_combined, pars_SMD, sDR)
        x, t, Rad, PBH, TUn, DRad = SolDR.Solt()
        
        # Stocker les résultats pour ce type de distribution
        results['dist'][sDR][typ] = (x, t, Rad, PBH, TUn, DRad)
        
        # Calculate and print results
        rDR_rRad = (DRad[-1] / Rad[-1])
        EV_EQ = (bh.gstar(TUn[-1])/bh.gstar(0.75e-9)) * (bh.gstarS(0.75e-9)/bh.gstarS(TUn[-1]))**(4./3.)
        DNEff = ((8./7.)*(4./11.)**(-4./3.) + 3.045) * rDR_rRad * EV_EQ
        
        print(f"Type {typ} ({name}), sDR={sDR}: 10**Mi = {10**Mi}, DNeff = {DNEff}, DNeff_mono = {DNEff_m}, Ratio = DNeff/DNeff_mono = {DNEff/DNEff_m}, Diff = 100.*(DNEff-DNEff_m)/DNEff_m % = {100.*(DNEff-DNEff_m)/DNEff_m} %")

#----------------------------------------#
#       Figures uniquement pour sDR=2.0  #
#----------------------------------------#

if sDR_fig in results['mono']:
    print("\n=== Generating plots for sDR=2.0 ===")
    
    # Récupération des données déjà calculées
    xm, tm, MBHm, astm, Radm, PBHm, TUnm, DRadm = results['mono'][sDR_fig]
    wm = -1. + (1/3.)*(3*10**(-3*xm)*PBHm + 4*10**(-4*xm)*Radm)/(10**(-3*xm)*PBHm + 10**(-4*xm)*Radm)
    
    # Création des figures
    fig, ax = plt.subplots(2, 2, figsize=(15., 10.))

    # Plot each distribution
    for typ, params in distribution_params.items():
        if typ in results['dist'][sDR_fig]:
            x, t, Rad, PBH, TUn, DRad = results['dist'][sDR_fig][typ]
            w = -1. + (1/3.)*(3*10**(-3*x)*PBH + 4*10**(-4*x)*Rad)/(10**(-3*x)*PBH + 10**(-4*x)*Rad)
            
            typ_MD = typ % 5
            color = colors[typ_MD]
            name = params["name"]

            # Tracé des courbes
            ax[0, 0].plot(x, w, color=color, label=f'{name}', lw=2)
            ax[0, 1].plot(x, 10**-x*Rad, color=color, label=f'R ({name})', lw=2)
            ax[0, 1].plot(x, PBH, color=color, linestyle='--', label=f'PBH ({name})', lw=2)
            ax[1, 0].plot(x, TUn, color=color, label=f'{name}', lw=2)
            ax[1, 1].plot(x, DRad/Rad, color=color, label=f'{name}', lw=2, zorder=10)

    # Ajout de la solution monochromatique pour comparaison
    ax[0, 0].plot(xm, wm, color='black', linestyle=':', label='Mono', lw=2)
    ax[0, 1].plot(xm, 10**-xm*Radm, color='black', linestyle=':', label='R-Mono', lw=2)
    ax[0, 1].plot(xm, PBHm, color='red', linestyle=':' , label='PBH-Mono', lw=2)
    ax[1, 0].plot(xm, TUnm, color='black', linestyle=':', label='Mono', lw=2)
    ax[1, 1].plot(xm, DRadm/Radm, color='black', linestyle=':', label='Mono', lw=2)

    # Configuration des graphiques
    ax[0, 0].set_ylim(0., 0.35)
    ax[0, 0].set_title(r"$M_{\rm PBH}^{\rm in} = 10^{" + f"{Mi}" + r"}\, \mathrm{g}$, "r"$a_\star = " +f"{asi}$")
    ax[0, 0].set_xlabel(r"$\log(a)$")
    ax[0, 0].set_ylabel(r"$\omega$")
    ax[0, 0].legend(loc="upper center", ncol=2, columnspacing=0.9, bbox_to_anchor=(0.5, 1.265), fontsize="small", framealpha=1.0, frameon=True, facecolor='white',
        edgecolor='black')

    ax[0, 1].set_yscale('log')
    ax[0, 1].set_xlabel(r"$\log(a)$")
    ax[0, 1].set_ylabel(r"$\rho_{i} a^4$")
    ax[0, 1].legend(loc="lower left", fontsize="small")

    ax[1, 0].set_ylabel(r"$T_{\rm plasma}$ [GeV]")
    ax[1, 0].set_xlabel(r"$\log(a)$")
    ax[1, 0].set_yscale('log')
    ax[1, 0].legend(loc="upper right", fontsize="small")

    ax[1, 1].set_ylim(1.e-4, 1.e1)
    ax[1, 1].set_ylabel(r"$n_\chi/n_\gamma^{\rm in}$")
    ax[1, 1].set_xlabel(r"$\log(a)$")
    ax[1, 1].set_yscale('log')
    ax[1, 1].legend(loc="upper center", ncol=2, columnspacing=0.9, bbox_to_anchor=(0.5, 1.), fontsize="small", framealpha=1.0, frameon=True, facecolor='white',
        edgecolor='black')

    prepare_for_eps_export(fig)
    check_export_compatibility(fig)
    plt.tight_layout()
    plt.savefig("ex_DNeff_SpinMassDist1_sDR=2.0.pdf", format='pdf', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()