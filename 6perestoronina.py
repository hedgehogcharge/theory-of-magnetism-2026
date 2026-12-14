import numpy as np
import matplotlib.pyplot as plt

nu = 9.4e9
w = 2 * np.pi * nu  
M0 = 160
gamma = 0.01761e9
alpha = 0.051

H_res = w / gamma

H_left = []
chi_l = []
chia_l = []

H_right = []
chi_r = []
chia_r = []

H_all = np.arange(0, 6000, 0.75)

for h in H_all:
    w0 = gamma * h
    if h < H_res:
        H_left.append(h)
        chi_l.append((gamma * M0 * w0) / (w0**2 - w**2))
        chia_l.append((gamma * M0 * w) / (w0**2 - w**2))
    elif h > H_res:
        H_right.append(h)
        chi_r.append((gamma * M0 * w0) / (w0**2 - w**2))
        chia_r.append((gamma * M0 * w) / (w0**2 - w**2))

plt.figure(figsize=(7.2, 5.0))
plt.plot(H_left, chi_l, color="C0")
plt.plot(H_left, chia_l, color="C1")
plt.plot(H_right, chi_r, color="C0", label=r"$\chi$")
plt.plot(H_right, chia_r, color="C1", label=r"$\chi_a$")

plt.axvline(H_res, linestyle="--", c='r', linewidth=1, label=r"$H_0=\omega/\gamma$")
plt.xlabel(r"$H_0$, Э")
plt.ylabel(r"$\chi, \chi_a$")
plt.ylim(-1.0, 1.0)
plt.legend(fontsize=12)
plt.tight_layout()
plt.savefig("plot1.pdf", dpi=200)
plt.show()

chi_1 = []
chi_2 = []
chia_1 = []
chia_2 = []

for h in H_all:
    w0 = gamma * h
    znam = (w0**2 - (1 + alpha**2) * w**2)**2 + (2 * alpha * w * w0)**2
    
    re_chi = (gamma**2 * M0 * h * (w0**2 - (1 + alpha**2) * w**2)) / znam
    im_chi = (alpha * gamma * M0 * w * (w0**2 + (1 + alpha**2) * w**2)) / znam
    re_chia = (gamma * M0 * w * (w0**2 - (1 + alpha**2) * w**2)) / znam
    im_chia = (2 * alpha * gamma**2 * M0 * h * w**2) / znam
    
    chi_1.append(re_chi)
    chi_2.append(im_chi)
    chia_1.append(re_chia)
    chia_2.append(im_chia)

plt.figure(figsize=(7.2, 5.0))
plt.plot(H_all, chi_1, label=r"$\chi'$", c='g')
plt.plot(H_all, chi_2, label=r"$\chi''$", linewidth=4, color='lightblue')
plt.plot(H_all, chia_1, label=r"$\chi_a'$", c='orange')
plt.plot(H_all, chia_2, label=r"$\chi_a''$", ls='--')

plt.axvline(H_res, linestyle="--", c='r', linewidth=1, label=r"$H_0=\omega/\gamma$")
plt.xlabel(r"$H_0$, Э")
plt.ylabel(r"Re, Im части $\chi, \chi_a$")
plt.legend(fontsize=12)
plt.tight_layout()
plt.savefig("plot2.pdf", dpi=200)
plt.show()
