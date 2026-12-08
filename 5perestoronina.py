import numpy as np
import matplotlib.pyplot as plt

M0, A, alpha, gamma = 20.0, 2.0e-7, 0.05, 1.76e7
H_W = 2 * np.pi * alpha * M0
omega_m = 4 * np.pi * gamma * M0

def params(K):
    d0 =np.sqrt(A / K)
    Q =K / (2 * np.pi * M0**2)
    mu_D =gamma * d0 / alpha
    V_W = 2* np.pi * M0*gamma *d0 / np.sqrt(1 + 1 / (2 * Q))
    return d0, Q, mu_D, V_W

def rk4(H, t_max, dt, d0, Q):
    t = np.arange(0, t_max + dt, dt)
    q, phi = np.zeros_like(t), np.zeros_like(t)
    
    def f(p):
        dp = (gamma * H_W / (1 + alpha**2)) * (H / H_W - np.sin(2 * p))
        d = d0 / np.sqrt(1 + np.sin(p)**2 / Q)
        dq = d * (omega_m * np.sin(p) * np.cos(p) + alpha * dp)
        return dq, dp

    for i in range(len(t) - 1):
        p = phi[i]
        dq1, dp1 = f(p)
        dq2, dp2 = f(p + 0.5 * dt * dp1)
        dq3, dp3 = f(p + 0.5 * dt * dp2)
        dq4, dp4 = f(p + dt * dp3)
        q[i+1] = q[i] + (dt / 6) * (dq1 + 2*dq2 + 2*dq3 + dq4)
        phi[i+1] = p + (dt / 6) * (dp1 + 2*dp2 + 2*dp3 + dp4)
        
    V = np.gradient(q, t)
    return t, q, phi, V

d0, Q, mu_D, V_W = params(2.5e4)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for h in [0.2, 0.6, 0.95]:
    t, q, phi, V = rk4(h * H_W, 300e-9, 1e-11, d0, Q)
    ax[0].plot(t*1e9, V, label=f"{h} H_W")
    ax[1].plot(t*1e9, phi, label=f"{h} H_W")
ax[0].set_xlabel("t, нс"); ax[0].set_ylabel("V, см/с"); ax[0].legend()
ax[1].set_xlabel("t, нс"); ax[1].set_ylabel("phi, рад"); ax[1].legend()
plt.tight_layout()
plt.savefig("2.png", dpi=150)

fig, ax = plt.subplots(3, 1, figsize=(8, 8))
for h in [1.5, 3.0]:
    t, q, phi, V = rk4(h * H_W, 200e-9, 1e-11, d0, Q)
    ax[0].plot(t*1e9, V, label=f"{h} H_W")
    ax[1].plot(t*1e9, q, label=f"{h} H_W")
    ax[2].plot(t*1e9, phi, label=f"{h} H_W")
ax[0].set_ylabel("V, см/с"); ax[0].legend()
ax[1].set_ylabel("q, см"); ax[1].legend()
ax[2].set_ylabel("phi, рад"); ax[2].set_xlabel("t, нс"); ax[2].legend()
plt.tight_layout()
plt.savefig("3.png", dpi=150)

H_arr = np.linspace(0, 5 * H_W, 30)
V_avg = []
for H in H_arr:
    t, q, _, _ = rk4(H, 500e-9, 2e-11, d0, Q)
    idx = len(t) // 2
    V_avg.append((q[-1] - q[idx]) / (t[-1] - t[idx]))

H_an = np.linspace(H_W, 5 * H_W, 200)
V_an = 2 * np.pi * gamma * M0 * d0 * (alpha**2 / (1 + alpha**2)) * (
    H_an / H_W + (alpha**-2 * H_W) / (H_an + np.sqrt(H_an**2 - H_W**2))
)

plt.figure(figsize=(7, 5))
plt.plot(H_arr / H_W, np.array(V_avg) / V_W, 'o-', label="Численный расчет (RK4)")
plt.plot(H_an / H_W, V_an / V_W, 'r-', label="Аналитика (формула 3)")
plt.xlabel("H / H_W"); plt.ylabel("<V> / V_W")
plt.legend()
plt.tight_layout()
plt.savefig("4VH.png", dpi=150)

d0_s, Q_s, _, V_W_s = params(2.0e3)
H_arr_s = np.linspace(0, H_W, 30)
V_avg_s = []
for H in H_arr_s:
    t, q, _, _ = rk4(H, 500e-9, 2e-11, d0_s, Q_s)
    idx = len(t) // 2
    V_avg_s.append((q[-1] - q[idx]) / (t[-1] - t[idx]))

plt.figure(figsize=(7, 5))
plt.plot(H_arr_s / H_W, np.array(V_avg_s) / V_W_s, 'o-')
plt.xlabel("H / H_W"); plt.ylabel("<V> / V_W")
plt.tight_layout()
plt.savefig("4VHsmallK.png", dpi=150)
