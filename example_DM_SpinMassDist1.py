###################################################################################################
#                                                                                                 #
#                               Primordial Black Hole Evaporation                                 #
#                         Dark Matter Production from Hawking Radiation                           #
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

from SolFBEqs_Mono import FBEqs_Sol                         # Monochromatic Scenario
from SolFBEqs_SpinMassDist1 import FBEqs_Sol as FBSol_SMD    # Mass and Spin Distributions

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

Mc  = 7.  # Peak mass in g at formation  --> Taken here as a parameter
asc = 0.99  # PBH initial rotation a_star factor
#asc = 0.8
bi  = -3. # Initial PBH fraction

mDM = -3.  # Log10@Dark Matter mass, in GeV
#mDM = 0.
#mDM = 1.
sDM = 0.5  # Dark Matter spin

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
# Couleurs pour les courbes
colors = ['#009C3B', '#FF5733', '#5D9CF3', '#66023C', '#FFC300']

# Création des figures
fig, ax = plt.subplots(2, 2, figsize=(15., 10.))

#----------------------------------------#
#       Sortie Terminal                 #
#----------------------------------------#

print("\n=== Results for different types of mass and spin distributions ===\n")

#------------------------------------------------------------------------------------------------------#
#          We call the solver, and save the arrays containing the full evolution of the PBH,           #
#    SM and DR comoving energy densities, together with the evolution of the PBH mass and spin         #
#                              as function of the log_10 @ scale factor.                               #
#               We compute for both monochromatic and mass & spin distribution scenario                #
#------------------------------------------------------------------------------------------------------#
rc = 1.053672e-5*bh.cm_in_invkeV**-3*1.e-18   # Critical density in GeV^3

T0 = 2.34865e-13  # Temperature today in GeV

#+++++++++++++++++++++++++++++#
#        Monochromatic        #
#+++++++++++++++++++++++++++++#

start = time.time()

Oh2m = FBEqs_Sol(Mc, asc, bi, mDM, sDM)

xm, tm, MBHm, astm, Radm, PBHm, TUnm, NDBEm, Tev  = Oh2m.Solt()
wm = -1. + (1/3.)*(3*10**(-3*xm)*PBHm + 4*10**(-4*xm)*Radm)/(10**(-3*xm)*PBHm + 10**(-4*xm)*Radm)
end = time.time()

nphim = (2.*zeta(3)/np.pi**2)*TUnm[0]**3         # Initial photon number density -> Monochromatic case
Oh2m = NDBEm[-1] * nphim * 10.**(-3.*xm[-1]) * 10.**mDM * (bh.gstarS(T0)/bh.gstarS(TUnm[-1]))*(T0/TUnm[-1])**3*(1/rc)

print(f"Monochromatic Time {end - start} s\n")
print(f"(Monochromatic), sDM={sDM}: 10**Mi = {10**Mc}, Oh2_mono = {Oh2m}")

#+++++++++++++++++++++++++++++#
#       Mass Distribution     #
#+++++++++++++++++++++++++++++#
# Boucle sur les distributions de masse et de spin
for typ, params in distribution_params.items():
    typ_SD = typ // 5  # 0 ou 1
    typ_MD = typ % 5   # 0 à 4

    # Vérification de la cohérence spin pour les distributions Merger
    # Si asi est compatible avec Merger, on ignore Gaussian (typ_SD=0)
    if 0.4 <= asc <= 0.94 and typ_SD == 0:
        continue  # Skip Gaussian
# Si asi est hors limites pour Merger, on ignore Merger
    elif typ_SD == 1 and (asc < 0.4 or asc > 0.94):
        continue

    # Récupération des paramètres
    pars_MD = params["mass_pars"]
    pars_SD = params["spin_pars"]
    name = params["name"]  # Nom complet (crucial pour les légendes)
    color = colors[typ_MD] # Couleur basée sur typ_MD seulement

    # Construction des arguments pour FBSol_SMD
    typ_combined = [typ_MD, typ_SD]  # typ//5 donne le typ_MD (0-4), typ_SD est déduit
    pars_SMD = [pars_MD, pars_SD]
    
    Oh2 = FBSol_SMD(Mc, asc, bi, typ_combined, pars_SMD, mDM, sDM)

    x, t, Rad, PBH, TUn, NDBE  = Oh2.Solt()
    w = -1. + (1/3.)*(3*10**(-3*x)*PBH + 4*10**(-4*x)*Rad)/(10**(-3*x)*PBH + 10**(-4*x)*Rad)
    nphi = (2.*zeta(3)/np.pi**2)*TUn[0]**3           # Initial photon number density

#------------------------------------------------------------#
#                                                            #
#                     Conversion to Oh^2                     #
#                                                            #
#------------------------------------------------------------#

    Oh2  = NDBE[-1] * nphi * 10.**(-3.*x[-1]) * 10.**mDM * (bh.gstarS(T0)/bh.gstarS(TUn[-1]))*(T0/TUn[-1])**3*(1/rc)

#print(Oh2,Oh2m)
#print("Oh^2/Oh^2_mono = {}, Diff = {} %".format(Oh2/Oh2m, 100.*(Oh2-Oh2m)/Oh2m))
    print(f"Type {typ} ({name}), sDM={sDM}: 10**Mi = {10**Mc}, Oh2 = {Oh2}, Oh2_mono = {Oh2m}, Ratio = Oh2/Oh2_mono = {Oh2/Oh2m}, Diff = 100.*(Oh2-Oh2_mono)/Oh2_mono % = {100.*(Oh2-Oh2m)/Oh2m} %")

#===========================#
#           Plots           #
#===========================#

    ax[0, 0].plot(x, w, color=color, label=f'{name}', lw = 2)
    ax[0, 1].plot(x, 10**-x*Rad, color=color, label=f'R ({name})', lw = 2)
    ax[0, 1].plot(x, PBH, color=color, linestyle='--', label=f'PBH ({name})', lw = 2)
    ax[1, 0].plot(x, TUn, color=color, label=f'{name}', lw = 2)
    ax[1, 1].plot(x, NDBE, color=color, label=f'{name}', lw = 2, zorder=10)

# Ajout de la solution monochromatique pour comparaison
ax[0, 0].plot(xm, wm, color='black', linestyle=':', label='Mono', lw = 2)
ax[0, 1].plot(xm, 10**-xm*Radm, color='black', linestyle=':', label='R-Mono', lw = 2)
ax[0, 1].plot(xm, PBHm, color='red', linestyle=':' , label='PBH-Mono', lw = 2)
ax[1, 0].plot(xm, TUnm, color='black', linestyle=':', label='Mono', lw = 2)
ax[1, 1].plot(xm, NDBEm, color='black', linestyle=':', label='Mono', lw = 2)

# Configuration des graphiques
ax[0,0].set_ylim(0., 0.35)
ax[0,0].set_title(rf"$M_{{\rm PBH}}^{{\rm in}}=10^{{{int(Mc)}}}\,$g, $a_\star={asc}$, $m_{{\rm DM}}=10^{{{int(mDM)}}}\,$GeV")
ax[0,0].set_xlabel(r"$\log(a)$")
ax[0,0].set_ylabel(r"$\omega$")
ax[0,0].legend(loc="upper center", ncol=2, columnspacing=0.9, bbox_to_anchor=(0.5, 1.265), fontsize="small", framealpha=1.0, frameon=True, facecolor='white',
    edgecolor='black')

ax[0,1].set_yscale('log')
ax[0,1].set_xlabel(r"$log(a)$")
ax[0,1].set_ylabel(r"$\rho_{i} a^4$ [GeV$^4$]")
ax[0,1].legend(loc="lower left", fontsize = "small")


ax[1,0].set_ylabel(r"$T_{\rm plasma}$ [GeV]")
ax[1,0].set_xlabel(r"$log(a)$")
ax[1,0].set_yscale('log')
ax[1,0].legend(loc="upper right", fontsize="small")



#ax[1,1].plot(x, NDBE, label=r"$\sigma=0.5$", color = '#66023C')
#ax[1,1].plot(xm, NDBEm, label=r"Mono", color = '#66023C', linestyle='--')
ax[1,1].set_ylabel(r"$n_\chi/n_\gamma^{\rm in}$")
ax[1,1].set_xlabel(r"$log(a)$")
ax[1,1].set_yscale('log')
ax[1,1].legend(loc="lower left", fontsize = "small")

#----------------------------------------#
#       Figures                         #
#----------------------------------------#

print("\n=== Generating plots ===")

prepare_for_eps_export(fig)
check_export_compatibility(fig)  # Optionnel
plt.tight_layout()
plt.savefig(f"ex_OmegaDM_SpinMassDist_asi={asc}_mDM={mDM}.pdf", format='pdf', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()


