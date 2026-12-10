import numpy as np
import matplotlib.pyplot as plt

TC = 300
TN = 280
aP = 5e-4
betaP = 5e-8
aM = 30.0
betaM = 300.0
kappa = -1e-3

Delta = betaP * betaM - kappa**2
TN_tilde = (aM * TN - (kappa * aP / betaP) * TC) / (aM - kappa * aP / betaP)

T = np.arange(0.0, 350.1, 0.1)

P_arr = np.zeros_like(T)
M_arr = np.zeros_like(T)
chi_e = np.zeros_like(T)
chi_m = np.zeros_like(T)

for i in range(len(T)):
    t = T[i]
    ap = aP * (t - TC)
    am = aM * (t - TN)
    
    if ap > 0 and am > 0:
        P_arr[i] = 0.0
        M_arr[i] = 0.0
        chi_e[i] = 1.0 / ap
        chi_m[i] = 1.0 / am
        
    elif ap < 0 and (am - kappa * ap / betaP) > 0:
        P2 = -ap / betaP
        P_arr[i] = np.sqrt(P2)
        M_arr[i] = 0.0
        chi_e[i] = -1.0 / (2.0 * ap)
        chi_m[i] = 1.0 / (am - kappa * ap / betaP)
        
    elif am < 0 and (ap - kappa * am / betaM) > 0:
        M2 = -am / betaM
        P_arr[i] = 0.0
        M_arr[i] = np.sqrt(M2)
        chi_e[i] = 1.0 / (ap - kappa * am / betaM)
        chi_m[i] = -1.0 / (2.0 * am)
        
    else:
        P2 = (kappa * am - betaM * ap) / Delta
        M2 = (kappa * ap - betaP * am) / Delta
        if Delta > 0 and P2 > 0 and M2 > 0:
            P_arr[i] = np.sqrt(P2)
            M_arr[i] = np.sqrt(M2)
            chi_e[i] = betaM / (2.0 * Delta * P2)
            chi_m[i] = betaP / (2.0 * Delta * M2)

P_mu = P_arr / 3000.0

fig, axes = plt.subplots(3, 1, figsize=(6, 9), sharex=True,
                         gridspec_kw={'height_ratios': [1, 1, 1.1]})

axes[0].plot(T, P_mu, lw=1.8)
axes[0].set_ylabel(r'$P_z$, мкКл/см$^2$')
axes[0].set_title(r'Температурные зависимости $P_z$, $M_z$ и $|\chi_e|$, $|\chi_m|$')

axes[1].plot(T, M_arr, color='orange', lw=1.8)
axes[1].set_ylabel(r'$M_z$, Гс')

axes[2].semilogy(T, np.abs(chi_e), lw=1.6, label=r'$|\chi_e(T)|$')
axes[2].semilogy(T, np.abs(chi_m), lw=1.6, label=r'$|\chi_m(T)|$')
axes[2].set_ylabel(r'$|\chi|$, отн. ед.')
axes[2].set_xlabel('T, K')
axes[2].legend(loc='best')

for ax in axes:
    ax.axvline(TC, color='b', linestyle='--', lw=1.5, alpha=0.9)
    ax.axvline(TN, color='k', linestyle='--', lw=1.5, alpha=0.9)
    ax.axvline(TN_tilde, color='orange', linestyle='--', lw=1.5, alpha=0.9)

axes[-1].set_xlim(0, 350)
plt.tight_layout()
plt.savefig('plot.pdf')
plt.show()
