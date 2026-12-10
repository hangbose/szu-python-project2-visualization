from pathlib import Path

import matplotlib.pyplot as plt
from tasks import draw_frame
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from matplotlib.animation import FuncAnimation, PillowWriter

iris = load_iris()
X = iris.data[:, 2:4]
y = iris.target
train, val = train_test_split(
    np.arange(len(y)), test_size=0.3, stratify=y, random_state=42
)

scaler = StandardScaler().fit(X[train])
states = np.load("data/learning_states.npz")

weights = states["weights"]
biases = states["biases"]
history = np.loadtxt("data/learning_history.csv", delimiter=",", skiprows=1)

xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
grid = np.c_[xx.ravel(), yy.ravel()]

# Use the same split and parameters for the graph and the replay.
scores = scaler.transform(X) @ weights + biases[:, None, :]
correct = scores.argmax(axis=2) == y
np.testing.assert_array_equal(history[:, 0], np.arange(len(weights)))
np.testing.assert_allclose(correct[:, train].mean(axis=1), history[:, 1])
np.testing.assert_allclose(correct[:, val].mean(axis=1), history[:, 2])

fig, ax = plt.subplots(figsize=(9, 2.8), layout="constrained")
for column, label, color in [(1, "Train", "#225577"), (2, "Validation", "#bd541f")]:
    ax.step(history[:, 0], 100 * history[:, column], where="post",
            label=label, color=color, linewidth=1.6)
ax.set(xlabel="Epoch", ylabel="Accuracy (%)", xlim=(0, 300), ylim=(20, 102))
ax.set_xticks([0, 15, 50, 100, 150, 200, 250, 300])
ax.grid(axis="y", alpha=0.22)
ax.legend(loc="lower right", frameon=False, ncol=2)
Path("outputs").mkdir(exist_ok=True)
fig.savefig("outputs/learning_accuracy.png", dpi=180)
plt.close(fig)

for epoch in [0, 15, 300]:
    state = {"W": weights[epoch], "b": biases[epoch], "scaler": scaler}

    fig, ax = plt.subplots(figsize=(7, 5))

    draw_frame(ax, state, grid, xx.shape, X, y)

    ax.set_title(f"Epoch {epoch}    |    Validation {history[epoch, 2]:.1%}")
    fig.savefig(f"epoch_{epoch}.png", dpi=160)

    plt.close(fig)

# animation from 0 - 300
def update(epoch):
    ax.clear()

    state = {"W": weights[epoch], "b": biases[epoch], "scaler": scaler}

    draw_frame(ax, state, grid, xx.shape, X, y)
    ax.set_title(f"Epoch {epoch}    |    Validation {history[epoch, 2]:.1%}")

fig, ax = plt.subplots(figsize=(7, 5))

ani = FuncAnimation(fig, update, frames=range(len(weights)), interval=120, repeat=False)

ani.save("learning_replay.gif", writer=PillowWriter(fps=8))

plt.close(fig)
