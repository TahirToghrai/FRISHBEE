###################################################################################################
#                                                                                                 #
#                               Primordial Black Hole Evaporation                                 #
#                         Dark Matter Production from Hawking Radiation                           #
#                                 Considering Mass Distributions                                  #
#                                                                                                 #
#         Authors: Andrew Cheek, Lucien Heurtier, Yuber F. Perez-Gonzalez, Jessica Turner         #
#                                   Based on: arXiv:2212.XXXXX                                    #
#                                                                                                 #
###################################################################################################

import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import zeta

import BHProp as bh
from SolFBEqs_Mono import FBEqs_Sol                   # Monochromatic
from SolFBEqs_MassDist import FBEqs_Sol as FBSol_MD   # Mass Distributions

import time

def prepare_for_eps_export(fig):
    """Prépare la figure pour l'export EPS (opacité, fond blanc des légendes)."""
    from matplotlib.legend import Legend
    for obj in fig.findobj():
        if hasattr(obj, 'set_alpha'):
            obj.set_alpha(1.0)
        for attr in ['facecolor', 'edgecolor']:
            if hasattr(obj, f'get_{attr}'):
                color = getattr(obj, f'get_{attr}')()
                if len(color) > 3:
                    getattr(obj, f'set_{attr}')(color[:3])
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is not None:
            frame = legend.get_frame()
            frame.set_facecolor('white')
            frame.set_edgecolor('black')
            frame.set_alpha(1.0)

def check_export_compatibility(fig):
    from matplotlib.legend import Legend
    for obj in fig.findobj():
        if isinstance(obj, Legend):
            assert obj.get_frame().get_alpha() == 1.0
    print("Vérification EPS réussie !")

#----------------------------------------#
#           Main Parameters              #
#----------------------------------------#

Mi   = 7.0    # log10(Peak mass in g) -> 10^7 g
#Mi   = 5.0
#Mi   = 8.0
#asi  = 0.0    # initial spin (Schwarzschild)
asi  = 0.8
#asi  = 0.99
bi   = -3.0   # log10(beta') -> 1e-3
mDM  = -3.0   # log10(m_DM/GeV) -> light regime (1 MeV)
sDM  = 0.5    # DM spin (fermion)

# Paramètres des distributions
sig   = 1.0
alpha = 2.5   # radiation domination
gamma = 1.5   # pour une éventuelle log-Lorentz (non utilisée ici)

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
# Dictionnaire des types de distributions et leurs paramètres
distribution_params = {
    0: {"name": "Log-Normal", "pars": sig},          # typ=0: Log-Normal (sigma=1.0)
    1: {"name": "Power Law", "pars": [sig, alpha]},    # typ=1: Power Law (sigma=1.0, alpha=2.5)
    2: {"name": "Critical Collapse", "pars": None},  # typ=2: Critical Collapse (pas de paramètre)
    3: {"name": "Metric Preheating", "pars": None},  # typ=3: Metric Preheating (pas de paramètre)
    4: {"name": "Multimodal", "pars": [sig, alpha]}  # typ=4: Multimodal (sigma=1.0, alpha=2.5)
}
# Couleurs pour les courbes
colors = ['#009C3B', '#FF5733', '#5D9CF3', '#66023C', '#FFC300']



# Création de la figure
fig, ax = plt.subplots(2, 2, figsize=(15., 10.))

#------------------------------------------------------------------#
#                 Solution monochromatique (référence)             #
#------------------------------------------------------------------#

print("Calcul de la solution monochromatique...")
start = time.time()
SolMono = FBEqs_Sol(Mi, asi, bi, mDM, sDM)
xm, tm, MBHm, astm, Radm, PBHm, TUnm, NDBEm, Tevm = SolMono.Solt()
end = time.time()
print(f"Temps monochromatique : {end - start:.2f} s")

# Calcul de Omega h^2 monochromatique
nphi = (2. * zeta(3) / np.pi**2) * TUnm[0]**3
rc   = 1.053672e-5 * bh.cm_in_invkeV**-3 * 1.e-18
T0   = 2.34865e-13
Oh2_mono = NDBEm[-1] * nphi * 10.**(-3.*xm[-1]) * 10.**mDM * \
           (bh.gstarS(T0) / bh.gstarS(TUnm[-1])) * (T0 / TUnm[-1])**3 / rc

print(f"Oh2_mono = {Oh2_mono:.6e}")

# Équation d'état w pour le cas monochromatique
wm = -1. + (1/3.) * (3 * 10**(-3*xm) * PBHm + 4 * 10**(-4*xm) * Radm) / \
                   (10**(-3*xm) * PBHm + 10**(-4*xm) * Radm)

#------------------------------------------------------------------#
#                 Boucle sur les distributions de masse            #
#------------------------------------------------------------------#

for typ, params in distribution_params.items():
    pars_MD = params["pars"]
    name = params["name"]
    color = colors[typ]
    
    print(f"Calcul pour la distribution {name} (typ={typ})...")
    start = time.time()
    SolMD = FBSol_MD(Mi, bi, typ, pars_MD, mDM, sDM)
    x, t, Rad, PBH, TUn, NDBE, Tev = SolMD.Solt()
    end = time.time()
    print(f"Temps {name} : {end - start:.2f} s")
    
    # Calcul de Omega h^2
    Oh2 = NDBE[-1] * nphi * 10.**(-3.*x[-1]) * 10.**mDM * \
          (bh.gstarS(T0) / bh.gstarS(TUn[-1])) * (T0 / TUn[-1])**3 / rc
    
    ratio = Oh2 / Oh2_mono
    diff_percent = 100. * (Oh2 - Oh2_mono) / Oh2_mono
    # Afficher TOUS les résultats
    print(f"Type {typ} ({name}), sDM={sDM}: 10**Mi = {10**Mi}, Oh2 = {Oh2}, Oh2_mono = {Oh2_mono}, Ratio = Oh2/Oh2_mono = {Oh2/Oh2_mono}, Diff = 100.*(Oh2-Oh2_mono)/Oh2_mono % = {100.*(Oh2-Oh2_mono)/Oh2_mono} %")
    # Équation d'état w
    w = -1. + (1/3.) * (3 * 10**(-3*x) * PBH + 4 * 10**(-4*x) * Rad) / \
                     (10**(-3*x) * PBH + 10**(-4*x) * Rad)
    
    # Tracé des courbes
    ax[0, 0].plot(x, w, color=color, label=name, lw=2)
    ax[0, 1].plot(x, 10**-x * Rad, color=color, label=f'R ({name})', lw=2)
    ax[0, 1].plot(x, PBH, color=color, linestyle='--', label=f'PBH ({name})', lw=2)
    ax[1, 0].plot(x, TUn, color=color, label=name, lw=2)
    ax[1, 1].plot(x, NDBE, color=color, label=name, lw=2)

# Ajout des courbes monochromatiques en pointillés noirs
ax[0, 0].plot(xm, wm, color='black', linestyle=':', label='Mono', lw=2)
ax[0, 1].plot(xm, 10**-xm * Radm, color='black', linestyle=':', label='R-Mono', lw=2)
ax[0, 1].plot(xm, PBHm, color='red', linestyle=':', label='PBH-Mono', lw=2)
ax[1, 0].plot(xm, TUnm, color='black', linestyle=':', label='Mono', lw=2)
ax[1, 1].plot(xm, NDBEm, color='black', linestyle=':', label='Mono', lw=2)

# Configuration des graphiques
ax[0, 0].set_ylim(0., 0.35)
ax[0,0].set_title(f"DM spin = {sDM}, $M_{{\\rm PBH}}^{{\\rm in}} = 10^{{{int(Mi)}}}\\, \\mathrm{{g}}$, $a_\\star = {asi}$, $m_{{\\rm DM}} = 10^{{{int(mDM)}}}$ GeV")
ax[0, 0].set_xlabel(r"$\log(a)$")
ax[0, 0].set_ylabel(r"$\omega$")
ax[0, 0].legend(loc="upper center", bbox_to_anchor=(0.45, 1.0), fontsize="small")

ax[0, 1].set_yscale('log')
ax[0, 1].set_xlabel(r"$\log(a)$")
ax[0, 1].set_ylabel(r"$\rho_{i} a^4$ [GeV$^4$]")
ax[0, 1].legend(loc="upper center", ncol=3, columnspacing=0.9, bbox_to_anchor=(0.5, 1.265),
                fontsize="small", framealpha=1.0, frameon=True, facecolor='white', edgecolor='black')

ax[1, 0].set_ylabel(r"$T_{\rm plasma}$ [GeV]")
ax[1, 0].set_xlabel(r"$\log(a)$")
ax[1, 0].set_yscale('log')
ax[1, 0].legend(loc="lower left", fontsize="small")

ax[1, 1].set_ylabel(r"$n_{\rm DM} / n_\gamma^{\rm in}$")
ax[1, 1].set_xlabel(r"$\log(a)$")
ax[1, 1].set_yscale('log')
ax[1, 1].legend(loc="upper left", fontsize="small")

plt.tight_layout()
prepare_for_eps_export(fig)
check_export_compatibility(fig)
plt.savefig(f"ex_OmegaDM_MassDist_asi={asi}_mDM={mDM}.pdf", format='pdf', dpi=300, bbox_inches='tight')
plt.show()
