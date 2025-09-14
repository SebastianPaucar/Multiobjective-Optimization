import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

def compute_crowding_distance(F, maximize=False):
    """
    Compute crowding distance for a set of solutions F (N x M).
    If maximize=True, the function computes distances using -F internally
    (so dominance is for maximization), but returns neighbors in ORIGINAL coords.
    Returns:
        distances: numpy array shape (N,)
        neighbors: list of N lists, each inner list length M with either
                   None or tuple(prev_value, next_value) IN THE ORIGINAL COORDS.
    """
    # Processed array used for sorting/distance (minimization convention)
    F_proc = -F if maximize else F.copy()
    n_points, n_obj = F_proc.shape

    distances = np.zeros(n_points)
    # neighbors[i][m] will be (prev_value, next_value) in ORIGINAL coords or None
    neighbors = [[None] * n_obj for _ in range(n_points)]

    for m in range(n_obj):
        sorted_idx = np.argsort(F_proc[:, m])
        f_min = F_proc[sorted_idx[0], m]
        f_max = F_proc[sorted_idx[-1], m]

        # mark boundaries for distance
        distances[sorted_idx[0]] = np.inf
        distances[sorted_idx[-1]] = np.inf
        neighbors[sorted_idx[0]][m] = None
        neighbors[sorted_idx[-1]][m] = None

        # avoid division by zero
        if f_max - f_min == 0:
            continue

        for k in range(1, n_points - 1):
            idx = sorted_idx[k]
            prev_proc = F_proc[sorted_idx[k - 1], m]
            next_proc = F_proc[sorted_idx[k + 1], m]

            # normalized contribution to crowding distance (on processed values)
            distances[idx] += (next_proc - prev_proc) / (f_max - f_min)

            # Convert neighbor endpoints back to ORIGINAL coordinates for plotting
            if maximize:
                # prev_proc and next_proc are negated values (-original), so negate back
                prev_orig = -prev_proc
                next_orig = -next_proc
            else:
                prev_orig = prev_proc
                next_orig = next_proc

            neighbors[idx][m] = (prev_orig, next_orig)

    return distances, neighbors


def extract_pareto(F, sense="min"):
    """
    Return Pareto front (array of points) for minimization (sense='min') or maximization ('max').
    The returned array contains the points in their ORIGINAL coords.
    """
    F_eff = -F if sense == "max" else F
    nds = NonDominatedSorting()
    front_idx = nds.do(F_eff, only_non_dominated_front=True)
    return F[front_idx]


def plot_with_boxes(ax, F_all, pareto, distances, neighbors, title, color):
    # plot all points
    ax.scatter(F_all[:, 0], F_all[:, 1], c="gray", alpha=0.4, label="All points")

    # plot pareto points
    ax.scatter(pareto[:, 0], pareto[:, 1], c=color, s=80, edgecolor="k", label="Pareto front")

    # annotate and draw boxes
    for i, (x, y) in enumerate(pareto):
        # text for crowding distance
        if np.isinf(distances[i]):
            txt = "∞"
        else:
            txt = f"{distances[i]:.2f}"
        ax.text(x, y + 0.03, txt, color="blue", ha="center", fontsize=9)

        # get neighbor ranges for each objective
        # neighbors[i] is a list [range_obj0, range_obj1] where each may be None or (prev, next)
        nb = neighbors[i]
        # only draw box if both objective neighbor ranges exist (i.e., not a boundary or degenerate)
        if nb[0] is None or nb[1] is None:
            continue

        x_prev, x_next = nb[0]
        y_prev, y_next = nb[1]

        # compute lower-left corner and width/height safely (use min/max)
        x_low = min(x_prev, x_next)
        x_high = max(x_prev, x_next)
        y_low = min(y_prev, y_next)
        y_high = max(y_prev, y_next)

        width = x_high - x_low
        height = y_high - y_low

        # draw dashed rectangle (semi-transparent)
        rect = Rectangle((x_low, y_low), width, height,
                         linewidth=1.25, edgecolor="blue",
                         facecolor="none", linestyle="--", alpha=0.8)
        ax.add_patch(rect)

    ax.set_title(title)
    ax.set_xlabel("Objective 1")
    ax.set_ylabel("Objective 2")
    ax.legend()


if __name__ == "__main__":
    np.random.seed(42)
    F = np.random.rand(40, 2)  # 40 random points in [0,1]^2

    # ---------- Minimization ----------
    pareto_min = extract_pareto(F, sense="min")
    dist_min, neigh_min = compute_crowding_distance(pareto_min, maximize=False)

    # ---------- Maximization ----------
    pareto_max = extract_pareto(F, sense="max")
    # compute on maximization internally, but neighbors returned are in original coords
    dist_max, neigh_max = compute_crowding_distance(pareto_max, maximize=True)

    # For consistent plotting we must keep neighbors indexed according to order of `pareto_*` arrays,
    # which compute_crowding_distance already does because it treats the input array as index-base 0..N-1.

    # Plot side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    plot_with_boxes(axes[0], F, pareto_min, dist_min, neigh_min,
                    "Crowding Distance (Minimization) - boxes correct", "red")
    plot_with_boxes(axes[1], F, pareto_max, dist_max, neigh_max,
                    "Crowding Distance (Maximization) - boxes correct", "green")

    plt.tight_layout()
    plt.savefig("crowding_distance_boxes_fixed.png", dpi=300)
    plt.show()

