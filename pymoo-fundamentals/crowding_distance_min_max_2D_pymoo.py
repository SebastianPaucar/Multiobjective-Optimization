import numpy as np
import matplotlib.pyplot as plt
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


# ============================================================
# Manual crowding distance computation
# ============================================================
def compute_crowding_distance(F):
    """
    Compute crowding distance for a set of objective vectors F.
    Works for minimization.
    """
    n_points, n_obj = F.shape
    distance = np.zeros(n_points)

    # For each objective
    for m in range(n_obj):
        sorted_indices = np.argsort(F[:, m])
        f_min, f_max = F[sorted_indices[0], m], F[sorted_indices[-1], m]

        # Boundary solutions get infinite distance
        distance[sorted_indices[0]] = np.inf
        distance[sorted_indices[-1]] = np.inf

        # Interior solutions
        if f_max - f_min == 0:
            continue  # avoid division by zero

        for i in range(1, n_points - 1):
            prev = F[sorted_indices[i - 1], m]
            next_ = F[sorted_indices[i + 1], m]
            distance[sorted_indices[i]] += (next_ - prev) / (f_max - f_min)

    return distance


# ============================================================
# Compute Pareto front for minimization or maximization
# ============================================================
def pareto_front(F, sense="min"):
    """
    Extract Pareto front (minimization or maximization).
    - sense = "min" or "max"
    """
    if sense == "max":
        # Flip sign → convert to minimization
        F_eff = -F
    else:
        F_eff = F

    nds = NonDominatedSorting()
    front = nds.do(F_eff, only_non_dominated_front=True)
    pareto_front = F[front]
    return pareto_front


# ============================================================
# Main script
# ============================================================
if __name__ == "__main__":
    np.random.seed(42)
    F = np.random.rand(40, 2)  # 40 points in [0,1]^2

    # --- Minimization case ---
    pareto_min = pareto_front(F, sense="min")
    cd_min = compute_crowding_distance(pareto_min)

    # --- Maximization case ---
    pareto_max = pareto_front(F, sense="max")
    cd_max = compute_crowding_distance(-pareto_max)  # flip sign for CD

    # ========================================================
    # Plot results
    # ========================================================
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    # --- Minimization ---
    ax[0].scatter(F[:, 0], F[:, 1], c="gray", alpha=0.5, label="All points")
    ax[0].scatter(pareto_min[:, 0], pareto_min[:, 1], c="red", s=80, label="Pareto front")
    for i, (x, y) in enumerate(pareto_min):
        ax[0].text(x, y + 0.02, f"{cd_min[i]:.2f}", color="blue", ha="center")
    ax[0].set_title("Crowding Distance (Minimization)")
    ax[0].set_xlabel("Objective 1")
    ax[0].set_ylabel("Objective 2")
    ax[0].legend()

    # --- Maximization ---
    ax[1].scatter(F[:, 0], F[:, 1], c="gray", alpha=0.5, label="All points")
    ax[1].scatter(pareto_max[:, 0], pareto_max[:, 1], c="green", s=80, label="Pareto front")
    for i, (x, y) in enumerate(pareto_max):
        ax[1].text(x, y + 0.02, f"{cd_max[i]:.2f}", color="blue", ha="center")
    ax[1].set_title("Crowding Distance (Maximization)")
    ax[1].set_xlabel("Objective 1")
    ax[1].set_ylabel("Objective 2")
    ax[1].legend()

    plt.tight_layout()
    plt.savefig("crowding_distance_min_vs_max.png", dpi=300)
    plt.show()

