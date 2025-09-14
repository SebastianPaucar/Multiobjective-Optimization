import numpy as np
import matplotlib.pyplot as plt
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

# 1. Generate random values in [0,1]^3 (100 points)
F = np.random.rand(100, 3)

# 2. Apply Non-dominated Sorting (minimization)
nds = NonDominatedSorting()
front_min = nds.do(F, only_non_dominated_front=True)
pareto_front_min = F[front_min]

# 3. Apply Non-dominated Sorting (maximization → flip sign)
front_max = nds.do(-F, only_non_dominated_front=True)
pareto_front_max = F[front_max]

# 4. Plot all points and both Pareto fronts in 3D
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")

# All random points
ax.scatter(F[:, 0], F[:, 1], F[:, 2], c="gray", alpha=0.3, label="All points")

# Pareto minimization front
ax.scatter(pareto_front_min[:, 0], pareto_front_min[:, 1], pareto_front_min[:, 2],
           c="red", s=50, label="Pareto Front (minimization)")

# Pareto maximization front
ax.scatter(pareto_front_max[:, 0], pareto_front_max[:, 1], pareto_front_max[:, 2],
           c="blue", s=50, marker="^", label="Pareto Front (maximization)")

ax.set_xlabel("Objective 1")
ax.set_ylabel("Objective 2")
ax.set_zlabel("Objective 3")
ax.set_title("Pareto Fronts from Random Points")

ax.legend()
plt.tight_layout()

# 5. Save the plot
plt.savefig("pareto_front_min_max.png", dpi=300)
plt.show()

