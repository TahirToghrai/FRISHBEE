###################################################################################################
#                                                                                                 #
#                               Primordial Black Hole Evaporation                                 #
#                         Dark Matter Production from Hawking Radiation                           #
#                    Abundance vs. mDM for Mass Distributions (2‑panel figure)                    #
#                                                                                                 #
#         Authors: Andrew Cheek, Lucien Heurtier, Yuber F. Perez-Gonzalez, Jessica Turner         #
#                                   Based on: arXiv:2212.XXXXX                                    #
#                                                                                                 #
###################################################################################################

import sys
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import zeta
import time

import BHProp as bh
from SolFBEqs_Mono import FBEqs_Sol                   # Monochromatic
from SolFBEqs_MassDist import FBEqs_Sol as FBSol_MD   # Mass Distributions

# ----------------------  Fonctions d'export (identiques à vos scripts) ---------------------- #
def prepare_for_eps_export(fig):
    from matplotlib.legend import Legend
    for obj in fig.findobj():
        if hasattr(obj, 'set_alpha'): obj.set_alpha(1.0)
        for attr in ['facecolor', 'edgecolor']:
            if hasattr(obj, f'get_{attr}'):
                color = getattr(obj, f'get_{attr}')()
                if len(color) > 3: getattr(obj, f'set_{attr}')(color[:3])
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is not None:
            legend.get_frame().set_facecolor('white')
            legend.get_frame().set_edgecolor('black')
            legend.get_frame().set_alpha(1.0)

def check_export_compatibility(fig):
    from matplotlib.legend import Legend
    for obj in fig.findobj():
        if isinstance(obj, Legend):
            assert obj.get_frame().get_alpha() == 1.0
    print("Vérification EPS réussie !")

# ------------------------------------  Paramètres principaux ----------------------------------- #
Mi   = 7.0      # log10(M_pbh / g)
asi  = 0.0      # spin fixe (Schwarzschild)
#asi  = 0.99
#asi  = 0.8
bi   = -3.0     # log10(beta')
sDM  = 0.5      # spin DM

# Paramètres des distributions de masse
sig   = 1.0
alpha = 2.5

# Fractions multimodales (calculées dans l'article)
W_LN, W_MP, W_CC, W_PL = 1.65e6, 3.98e5, 3.17e5, 29.9
W_total = W_LN + W_MP + W_CC + W_PL
alpha_LN = W_LN / W_total
alpha_MP = W_MP / W_total
alpha_CC = W_CC / W_total
alpha_PL = W_PL / W_total
print(f"Fractions multimodales: LN={alpha_LN:.4f}, MP={alpha_MP:.4f}, CC={alpha_CC:.4f}, PL={alpha_PL:.6f}")

# Dictionnaire des distributions
distribution_params = {
    0: {"name": "Log-Normal",        "pars": sig},
    1: {"name": "Power Law",         "pars": [sig, alpha]},
    2: {"name": "Critical Collapse", "pars": None},
    3: {"name": "Metric Preheating", "pars": None},
    4: {"name": "Multimodal",        "pars": [sig, alpha]},
}
colors = ['#009C3B', '#FF5733', '#5D9CF3', '#66023C', '#FFC300']

# Grille de mDM (en GeV) étendue pour voir la descente de Boltzmann
ns = 30
mDM_log_grid = np.linspace(-4., 16., num=ns, endpoint=True)  
mDM_grid = 10.**mDM_log_grid

Oh2_mono = np.zeros(len(mDM_grid))
Oh2_dist = {typ: np.zeros(len(mDM_grid)) for typ in distribution_params}

# Constantes
rc = 1.053672e-5 * bh.cm_in_invkeV**-3 * 1.e-18
T0 = 2.34865e-13

print("\n=== Début de la boucle sur mDM ===")
t_start = time.time()

for i, (mDM_val, mDM_log_val) in enumerate(zip(mDM_grid, mDM_log_grid)):
    print(f"\n--- mDM = 10^{mDM_log_val:.2f} GeV ---")

    # Monochromatic
    try:
        SolMono = FBEqs_Sol(Mi, asi, bi, mDM_log_val, sDM)
        xm, tm, MBHm, astm, Radm, PBHm, TUnm, NDBEm, Tevm = SolMono.Solt()
        nphi_mono = (2. * zeta(3) / np.pi**2) * TUnm[0]**3
        Oh2_mono[i] = NDBEm[-1] * nphi_mono * 10.**(-3.*xm[-1]) * mDM_val * \
                      (bh.gstarS(T0) / bh.gstarS(TUnm[-1])) * (T0 / TUnm[-1])**3 / rc
    except Exception as e:
        print(f"  Monochromatic failed: {e}")
        Oh2_mono[i] = np.nan

    # --- Distributions de masse ---
    for typ, params in distribution_params.items():
        try:
            SolMD = FBSol_MD(Mi, bi, typ, params["pars"], mDM_log_val, sDM)
            x, t, Rad, PBH, TUn, NDBE, Tev = SolMD.Solt()
            nphi_dist = (2. * zeta(3) / np.pi**2) * TUn[0]**3
            Oh2_dist[typ][i] = NDBE[-1] * nphi_dist * 10.**(-3.*x[-1]) * mDM_val * \
                               (bh.gstarS(T0) / bh.gstarS(TUn[-1])) * (T0 / TUn[-1])**3 / rc
        except Exception as e:
            print(f"  {distribution_params[typ]['name']} failed: {e}")
            Oh2_dist[typ][i] = np.nan

print(f"\nTemps total de la boucle : {time.time() - t_start:.2f} s")

# --- AJOUT : Nettoyage des NaN avant tracé ---
Oh2_mono = np.nan_to_num(Oh2_mono, nan=0.0)
for typ in distribution_params:
    Oh2_dist[typ] = np.nan_to_num(Oh2_dist[typ], nan=0.0)

# ------------------------------  Construction de la figure 2‑panneaux --------------------------- #
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# Définir le suffixe selon le spin (pour les labels)
if asi == 0.99:
    spin_suffix = " + Gaussian"
elif asi == 0.8:
    spin_suffix = " + Mergers"

# --- Panneau du haut : Ωh² en fonction de log10(mDM/GeV) ---
for typ, info in distribution_params.items():
    #label_name = info["name"] + spin_suffix   # à décommenter si vous voulez le suffixe
    label_name = info["name"]
    ax1.plot(mDM_log_grid, Oh2_dist[typ], label=label_name, color=colors[typ], lw=2)

ax1.plot(mDM_log_grid, Oh2_mono, 'k:', label='Monochromatic', lw=2)
ax1.axhline(0.1200, color='gray', linestyle='--', label='Planck 2018')
ax1.set_ylabel(r'$\Omega_{\rm DM}h^2$')
ax1.legend(loc='best', fontsize='small')
ax1.grid(True, alpha=0.3)
ax1.set_yscale('log')

# --- Calcul des croisements avec Planck ---
planck_val = 0.1200
crossings = []
for i in range(len(mDM_grid)-1):
    if (Oh2_mono[i] - planck_val) * (Oh2_mono[i+1] - planck_val) < 0:
        log_m1, log_m2 = np.log10(mDM_grid[i]), np.log10(mDM_grid[i+1])
        oh1, oh2 = Oh2_mono[i], Oh2_mono[i+1]
        log_m_cross = log_m1 + (log_m2 - log_m1) * (planck_val - oh1) / (oh2 - oh1)
        cross_val = 10**log_m_cross
        crossings.append(cross_val)
crossings = sorted(crossings)
if len(crossings) >= 2:
    m_cross1, m_cross2 = crossings[0], crossings[1]
else:
    m_cross1, m_cross2 = 0.5, 15.0

# Conversion en log10 pour l'axe x
m_cross1_log = np.log10(m_cross1)
m_cross2_log = np.log10(m_cross2)

# Zones colorées (sur l'axe x linéaire en log10)
ax1.axvspan(mDM_log_grid[0], m_cross1_log, alpha=0.15, color='lightblue')
ax1.axvspan(m_cross1_log, m_cross2_log, alpha=0.15, color='lightcoral')
ax1.axvspan(m_cross2_log, mDM_log_grid[-1], alpha=0.15, color='lightblue')

# Annotations (coordonnées x en log10)
ax1.annotate(r'Light DM', xy=(m_cross1_log - 0.7, 5e-3),
             fontsize=8, color='darkblue', ha='center', fontweight='bold')
ax1.annotate(r'Heavy DM', xy=(m_cross2_log + 0.7, 5e-3),
             fontsize=8, color='darkblue', ha='center', fontweight='bold')
ax1.annotate(r'Overproduction',
             xy=((m_cross1_log + m_cross2_log)/2, Oh2_mono.max()*0.3),
             fontsize=8, color='darkred', ha='center', fontweight='bold')

# Annotation T_BH (pic)
peak_idx = np.argmax(Oh2_mono)
m_peak = mDM_grid[peak_idx]
m_peak_log = np.log10(m_peak)
ax1.annotate(r'$m_{\rm DM} \sim T_{\rm BH}$',
             xy=(m_peak_log, Oh2_mono[peak_idx]),
             xytext=(m_peak_log + 1.5, Oh2_mono[peak_idx]*0.5),
             fontsize=9, color='black',
             arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

# --- AJOUT : Calcul robuste des limites verticales ---
def safe_min(arr):
    positive = arr[arr > 0]
    return positive.min() if len(positive) > 0 else np.nan

min_vals = [safe_min(Oh2_mono)] + [safe_min(Oh2_dist[t]) for t in distribution_params]
min_vals = [v for v in min_vals if not np.isnan(v)]
if min_vals:
    ymin = min(min_vals) * 0.5
else:
    ymin = 1e-10

ymax = max(Oh2_mono.max(), max([Oh2_dist[t].max() for t in distribution_params])) * 2.0
ax1.set_ylim(ymin, ymax)

# --- Panneau du bas : ratio en fonction de log10(mDM/GeV) ---
for typ, info in distribution_params.items():
    ax2.plot(mDM_log_grid, Oh2_dist[typ] / Oh2_mono, color=colors[typ], lw=2)

ax2.axhline(1.0, color='gray', linestyle=':')
ax2.set_xlabel(r'$\log_{10}(m_{\rm DM}/\mathrm{GeV})$')
ax2.set_ylabel(r'$\Omega_{\rm DM}h^2 / \Omega_{\rm DM}^{\rm mono}h^2$')
ax2.grid(True, alpha=0.3)
ax2.set_xlim(-4, 16)

print("\n=== Vérification des valeurs ===")
print(f"Oh2_mono max = {Oh2_mono.max():.3e} à mDM = {mDM_grid[np.argmax(Oh2_mono)]:.2f} GeV")
for typ, info in distribution_params.items():
    oh2 = Oh2_dist[typ]
    print(f"{info['name']:20} max = {oh2.max():.3e} à mDM = {mDM_grid[np.argmax(oh2)]:.2f} GeV")

# Titre général
fig.suptitle(rf"Schwarzschild BHs ($M_{{\rm PBH}}^{{\rm in}} = 10^{{{int(Mi)}}}\,$g, $a_\star = {asi}$, $s_{{\rm DM}} = {sDM}$)", fontsize=12)
#fig.suptitle(rf"Kerr BHs ($M_{{\rm PBH}}^{{\rm in}} = 10^{{{int(Mi)}}}\,$g, $a_\star = {asi}$, $s_{{\rm DM}} = {sDM}$)", fontsize=12)
plt.tight_layout()
prepare_for_eps_export(fig)
check_export_compatibility(fig)

# Nom du fichier adapté au spin
if asi == 0.0:
    fname = f"ex_OmegaDM_MassDist_asi={asi}.pdf"
else:
    suffix = "Gaussian" if asi == 0.99 else "Mergers"
    fname = f"ex_OmegaDM_SpinMassDist_asi={asi}_{suffix}.pdf"

plt.savefig(fname, format='pdf', dpi=300, bbox_inches='tight')
plt.show()