"""Plot classifier predictions without refitting the supplied models."""

import numpy as np


# Task 1 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # Background: predicted labels. Black-edged dots: measured labels.
    # Class IDs are discrete: interpolating between 0 and 2 would invent class 1.
    ax.pcolormesh(xx, yy, region, shading="nearest", cmap="viridis",
                  vmin=-0.5, vmax=2.5, alpha=0.3)
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=y,
        cmap="viridis",
        vmin=-0.5,
        vmax=2.5,
        s=25,
        edgecolors="black",
    )
    ax.set_xlabel("Petal length (cm)", fontsize=14)
    ax.set_ylabel("Petal width (cm)", fontsize=14)


# Task 1 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # All three panels use the same levels and colorbar.
    levels = np.linspace(0.0, 1.0, 11)

    for i in range(3):
        cf = axes[i].contourf(
            xx,
            yy,
            probabilities[:, :, i],
            levels=levels,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )

        axes[i].contour(
            xx, yy, probabilities[:, :, i], levels=[0.5], colors="white", linewidths=1
        )

        axes[i].set_title(class_names[i])
        axes[i].set_xlabel("Petal length (cm)")
        axes[i].set_ylabel("Petal width (cm)")

    axes[-1].figure.colorbar(cf, ax=axes, shrink=0.9, label="Probability")


def _label_3d(ax):
    ax.set_xlabel("Sepal width (cm)", labelpad=7)
    ax.set_ylabel("Petal length (cm)", labelpad=7)
    ax.set_zlabel("Petal width (cm)", labelpad=6)
    ax.view_init(elev=19, azim=-65)


# Task 2 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # The supplied binary model is fitted in raw feature units.
    points = ax.scatter(*X.T, c=y, cmap="coolwarm", depthshade=False)
    ax.legend(points.legend_elements()[0], ["versicolor", "virginica"],
              loc="upper center", ncol=2, frameon=False)

    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    # Intersect the plane with the observed range of petal widths at each
    # sepal width. For this model all four corners lie inside the x3 range.
    x2_values = np.array([X[:, 0].min(), X[:, 0].max()])
    x4_limits = np.array([X[:, 2].min(), X[:, 2].max()])
    x2_grid, x4_grid = np.meshgrid(x2_values, x4_limits)
    x3_grid = -(w2 * x2_grid + w4 * x4_grid + b) / w3
    ax.plot_surface(x2_grid, x3_grid, x4_grid, alpha=0.3, color="steelblue",
                    edgecolor="steelblue", linewidth=0.8, shade=False)
    _label_3d(ax)


# Task 3 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 11)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 15)
    x4 = np.linspace(X[:, 2].min(), X[:, 2].max(), 11)

    g2, g3, g4 = np.meshgrid(x2, x3, x4)
    probes = np.c_[g2.ravel(), g3.ravel(), g4.ravel()]
    p = model.predict_proba(probes)
    p_virginica = p[:, 1]  # classes_ = [1, 2]: versicolor, virginica
    sc = ax.scatter(
        *probes.T, c=p_virginica, cmap="viridis", vmin=0, vmax=1, s=8,
        depthshade=False
    )
    ax.figure.colorbar(sc, ax=ax, label="P(virginica)", pad=0.15, shrink=0.78)
    _label_3d(ax)


# Task 4 — replay the saved model states
def draw_frame(ax, state, grid, shape, X, y):
    W = state["W"]
    b = state["b"]
    scaler = state["scaler"]

    scores = scaler.transform(grid) @ W + b

    classes = scores.argmax(axis=1)

    region = classes.reshape(shape)

    xx = grid[:, 0].reshape(shape)
    yy = grid[:, 1].reshape(shape)

    plot_regions(ax, xx, yy, region, X, y)
