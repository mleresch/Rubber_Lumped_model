import numpy as np
import matplotlib.pyplot as plt

# Example parameters. Mass 1 is driven, and mass 2 has a compliant support.
m1, m2 = 2.0, 1.0              # Masses [kg]
km, cm = 20_000.0, 10.0        # Mount stiffness [N/m] and damping [N s/m]
ks, cs = 30_000.0, 12.0        # Support stiffness [N/m] and damping [N s/m]
F0 = 1.0                       # Force amplitude on mass 1 [N]

M = np.diag([m1, m2]) # mass matrix
K = np.array([[km, -km], [-km, km + ks]]) # stifness matrix
C = np.array([[cm, -cm], [-cm, cm + cs]]) # damping
force = np.array([F0, 0.0])

# The eigenvalues of M^(-1) K are the squared natural frequencies in rad/s.
eigenvalues = np.linalg.eigvals(np.linalg.solve(M, K))
fn = np.sqrt(np.sort(eigenvalues)) / (2 * np.pi)
print(f"Undamped natural frequencies: {fn[0]:.2f} Hz and {fn[1]:.2f} Hz")

# Each row of H stores the responses of the two masses at one frequency.
f = np.geomspace(fn[0] / 10, 5 * fn[1], 3000)
H = np.empty((len(f), 2), dtype=complex)
for j, frequency in enumerate(f):
    omega = 2 * np.pi * frequency
    Z = K + 1j * omega * C - omega**2 * M
    displacement = np.linalg.solve(Z, force)
    H[j] = displacement / F0  # Displacement per unit input force [m/N]

magnitude = 1000 * np.abs(H)  # Convert m/N to mm/N
phase = np.degrees(np.unwrap(np.angle(H), axis=0))

fig, (ax_mag, ax_phase) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
for i, label in enumerate(["Mass 1 (driven)", "Mass 2 (receiving)"]):
    ax_mag.loglog(f, magnitude[:, i], label=label)
    ax_phase.semilogx(f, phase[:, i], label=label)

ax_mag.set_title("Displacement response to harmonic force on mass 1")
ax_mag.set_ylabel("Magnitude [mm/N]")
ax_mag.legend()
ax_phase.set_ylabel("Phase relative to force [deg]")
ax_phase.set_xlabel("Excitation frequency [Hz]")
for ax in (ax_mag, ax_phase):
    ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()

# Recover complex displacement amplitudes [m] from the compliance [m/N].
X1 = F0 * H[:, 0]
X2 = F0 * H[:, 1]
T = np.abs(X2 / X1)
omega = 2 * np.pi * f
F_mount = (km + 1j * omega * cm) * (X1 - X2)  # Force on mass 2 [N]

fig_tf, (ax_t, ax_force) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
ax_t.loglog(f, T)
ax_t.axhline(1, color="gray", linestyle="--", label="Equal amplitudes")
ax_t.set_title("Displacement transmissibility and transmitted mount force")
ax_t.set_ylabel("T = |X2 / X1| [-]")
ax_t.legend()
ax_force.loglog(f, np.abs(F_mount))
ax_force.set_ylabel("Mount force amplitude [N]")
ax_force.set_xlabel("Excitation frequency [Hz]")
for ax in (ax_t, ax_force):
    ax.grid(True, which="both", alpha=0.3)
fig_tf.tight_layout()
plt.show()
