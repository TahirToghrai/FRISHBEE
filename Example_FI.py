###################################################################################################
#                                                                                                 #
#                               Primordial Black Hole Evaporation                                 #
#                            Purely Gravitational Interacting Dark Matter.                        #
#                                                                                                 #
#         Authors: Andrew Cheek, Lucien Heurtier, Yuber F. Perez-Gonzalez, Jessica Turner         #
#                                   Based on: arXiv:2107.xxxxx                                    #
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
import mpmath
from mpmath import polylog

import BHProp as bh

from SolFBEqs_Mono import FBEqs_Sol as FrIn1
#from Omega_h2_onlyDM import FrInPBH as FrIn1  # Pour PBH seul
from Omega_h2_FI import FrInPBH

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
    """Vérifie que la figure est prête pour l'export PDF"""
    from matplotlib.legend import Legend
    
    for obj in fig.findobj():
        if isinstance(obj, Legend):
            assert obj.get_frame().get_alpha() == 1.0
    print("Vérification PDF réussie !")

Mi    = 7.0  # Log10@ Initial BH mass in g
#ai    = 0.99   # Initial a* value, a* = 0. -> Schwarzschild, a* > 0. -> Kerr.
ai    = 0.0
bi    = -3.  # Log10@beta^\prime
mDM   = -3.   # Log10 @ DM Mass in GeV
mX    = 1.    # Log10 @ Mediaton Mass in GeV
mf    = -10.  # Log10 @ SM mass in GeV
sv    = -43.  # Log10 @ averaged cross section <sv>
BR    = 0.5   # Branching ratio to DM
g_DM  = 2     # DM degrees of freedom (Fermionic DM)
model = 1     # Type of model --> fixed here to be one


Oh2 = FrInPBH(Mi, ai, bi, mDM, mX, mf, sv, BR, g_DM, model) # Omega * h^2

Z = Oh2.Omegah2()

print('{:.7E}'.format(Mi), '{:.7E}'.format(bi), '{:.5E}'.format(ai), '{:.7E}'.format(mDM), '{:.5E}'.format(mX), Z, sep='\t')

rc  = 1.053672e-5 * bh.cm_in_invkeV**-3 * 1.e-18
T0  = 2.34865e-13
sDM = 0.5

ns  = 30
MDM = np.linspace(-2., 16, num=ns, endpoint=True)
Z1  = np.zeros(ns)

for i in range(ns):
     
     sol = FrIn1(Mi, ai, bi, MDM[i], sDM)
     x, t, MBH, ast, Rad, PBH, TUn, NDMH, Tev = sol.Solt()

     nphi = (2.*zeta(3)/np.pi**2) * TUn[0]**3

     Z1[i] = NDMH[-1] * nphi * 10.**(-3.*x[-1]) * 10.**MDM[i] * \
            (bh.gstarS(T0)/bh.gstarS(TUn[-1])) * \
            (T0/TUn[-1])**3 * (1/rc)

     print(Mi, MDM[i], Z1[i])
     #Oh2 = FrIn1(Mi, ai, bi, MDM[i], g_DM, model)
     #Z1[i] = Oh2.Omegah2()
    
     #print(Mi, MDM[i], Z1[i])

plt.plot(MDM, abs(Z1), 'o-', markersize=2, label=fr"Fermionic DM ($s_{{\rm DM}}=0.5$, $g_{{\rm DM}}={g_DM}$)")  # Affiche s=0.5
plt.xlabel(r"$m_{\rm DM}$")
#plt.ylim(1e-10, 1e3)  # Ajustez selon les valeurs de Z1
plt.ylabel(r"$\Omega h^2$")
#plt.legend(loc="upper right")
plt.legend(loc="lower center", ncol=2, columnspacing=0.9, bbox_to_anchor=(0.02, 0.02), fontsize="small", framealpha=1.0, frameon=True, facecolor='white',
    edgecolor='black')

plt.title(r"Schwarzschild BHs ($M_{\rm PBH}^{\rm in} = 10^{" + f"{Mi}" + r"}\, \mathrm{g}$, "r"$a_\star = " + f"{ai}" + r"$)", fontsize=12, pad=20)
#plt.title(r"Kerr BHs ($M_{\rm PBH}^{\rm in} = 10^{" + f"{Mi}" + r"}\, \mathrm{g}$, $a_\star = " + f"{ai}" + r"$)", fontsize=12, pad=20)
label = (r"Planck 2018 ($\Omega_{\mathrm{DM}} h^2 = 0.1200 \pm 0.0012$)"
         "\n(CMB+BAO, arXiv:1807.06209)")
plt.axhline(y=0.1200, alpha=0.5, color='#4E2A84', linestyle='--', label=label,lw=2)
m_cross1 = 0.48   # 1er croisement
m_cross2 = 12.90  # 2ème croisement

# Lignes verticales aux croisements
plt.axvspan(-2., m_cross1, 
            alpha=0.15, color='lightblue',
            label=r'Light/Heavy DM ($\Omega h^2 < \Omega h^2_{\rm Planck}$)')

plt.axvspan(m_cross1, m_cross2, 
            alpha=0.15, color='lightcoral',
            label=r'Overproduction ($\Omega h^2 > \Omega h^2_{\rm Planck}$)')

plt.axvspan(m_cross2, 16., 
            alpha=0.15, color='lightblue')

# Annotations repositionnées
plt.annotate(r'Light DM', xy=(-1.5, 5e-3),
             fontsize=8, color='darkblue',
             ha='center', fontweight='bold')
plt.annotate(r'Heavy DM', xy=(14.5, 5e-3),
             fontsize=8, color='darkblue',
             ha='center', fontweight='bold')
plt.annotate(r'Overproduction', xy=(6.7, 1e3),
             fontsize=8, color='darkred',
             ha='center', fontweight='bold')

# Annotation T_BH repositionnée
plt.annotate(r'$m_{\rm DM} \sim T_{\rm BH}$',
             xy=(6.7, 1.2e6), xytext=(9.5, 1e5),
             fontsize=9, color='black',
             arrowprops=dict(arrowstyle='->', 
                           color='black', lw=1.5))
plt.legend()
plt.yscale('log')
plt.ylim(1e-3, 1e7)

fig = plt.gcf() 
prepare_for_eps_export(fig)
check_export_compatibility(fig)
plt.tight_layout()
plt.savefig("Example_FI_ai=0.0.pdf", format='pdf', dpi=300, bbox_inches='tight', facecolor='white')
#plt.savefig("Example_FI_ai=0.99.pdf", format='pdf', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
