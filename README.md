# Project 2 · Classifier visualization

## 鸢尾花分类器可视化

[实验报告（PDF）](report/main.pdf) · [LaTeX 源码](report/main.tex) · [301 帧训练回放](learning_replay.gif) · [准确率曲线](outputs/learning_accuracy.png)

两种分类器使用相同的 105 朵训练样本和 45 朵验证样本。随机森林多分对了两朵 virginica。三维图使用另外拟合的二分类模型，展示全部 100 朵非 setosa 样本上的决策平面和概率变化。

| 二维模型 | 验证集答对数 | 准确率 | 图像 |
| --- | ---: | ---: | --- |
| 逻辑回归 | 41/45 | 91.1% | [分类区域](outputs/logistic_regions.png) · [概率图](outputs/logistic_probabilities.png) |
| 随机森林 | 43/45 | 95.6% | [分类区域](outputs/forest_regions.png) · [概率图](outputs/forest_probabilities.png) |

[三维决策平面](outputs/boundary_3d.png) · [三维概率网格](outputs/probability_3d.png)

### 项目结构

```text
.
├── main.py                 # Task 1–3 实验入口
├── tasks.py                # 绘图函数和单帧回放
├── read_model_states.py    # Task 4 训练回放入口
├── test_report.py          # 报告数据与生成文件的自动测试
├── requirements.txt        # Python 依赖清单
├── data/
│   ├── learning_states.npz  # 第 0 至 300 轮的权重和偏置
│   └── learning_history.csv # 每轮训练与验证准确率
├── outputs/                # Task 1–3 的六张图及 Task 4 的准确率曲线
├── epoch_0.png             # 初始状态
├── epoch_15.png            # 训练早期
├── epoch_300.png           # 最后一轮
├── learning_replay.gif     # 301 帧完整回放
├── report/                 # LaTeX 源码 main.tex 和报告 main.pdf
└── task-sources/           # 四项任务对应的课程讲义
```

### 代码如何配合

Iris 的 150 条样本通过 scikit-learn 的 `load_iris()` 直接加载，无需另行下载。训练回放还会读取仓库中 [data 目录](data/) 下的两个文件。

| 文件 | 主要功能 |
| --- | --- |
| [main.py](main.py) | 划分训练集与验证集，比较逻辑回归和随机森林。再用全部 100 朵非 setosa 样本拟合三维二分类模型，调用绘图函数保存六张图。 |
| [tasks.py](tasks.py) | `plot_regions` 和 `plot_probabilities` 绘制二维分类区域与各品种概率。`plot_boundary_3d` 和 `plot_probability_3d` 绘制决策平面与概率网格。`draw_frame` 用指定轮次的参数还原分类区域。 |
| [read_model_states.py](read_model_states.py) | 复用相同的分层划分和标准化方法，逐轮核对准确率，再调用 `draw_frame` 生成关键帧和动画。 |
| [test_report.py](test_report.py) | 检查类别交界处的着色、验证集误判、三维探测点概率、回放中的预测变化，以及图片和动画文件。 |

### 复现实验

在项目根目录执行以下命令。本次使用 Python 3.13。

```bash
python -m pip install -r requirements.txt
python main.py --completed
python read_model_states.py
python -m unittest -v test_report
```

第三条命令会核对全部 301 轮的准确率，生成 GIF、准确率曲线和 [第 0 轮](epoch_0.png)、[第 15 轮](epoch_15.png)、[第 300 轮](epoch_300.png) 三张关键帧。第 150 轮到第 300 轮，验证集有四朵花改变了预测。报告第 6 节列出了每次变化发生的轮次和坐标。

进入 `report` 目录，用 XeLaTeX 对 `main.tex` 编译两遍即可生成报告。源码直接引用项目中的图片。公开版封面已隐去个人姓名和学号。

---

## Original assignment

Use Matplotlib to show what fitted classifiers predict on the Iris dataset. The supplied `main.py` prepares the data, fits the models and calls the plotting functions. Complete the four required functions in `tasks.py`, then add an explained extension of your choice.

The four task links below open the original pages from the lecture. Iris is included with scikit-learn.

| Section | Lecture pages                                  |
| --- |------------------------------------------------|
| Task #1 · Compare classifiers | 15–21                                          |
| Task #2 · Draw a 3D boundary | 22–24                                          |
| Task #3 · Draw 3D probabilities | 25; page 26 shows an optional overlay          |
| Task #4 · Explain an extension | 27–29; page 26 gives another extension example |
| Checks and submission | 30                                             |

## Run the starter

Open a terminal in `project2-visualization-student`, then run:

```bash
python -m pip install -r requirements.txt
python main.py
```

The original starter had six unfinished plotting calls. In this completed project, running the pipeline generates six figures and reports `Unfinished plotting calls: 0`. Task #1 calls each of its two plotting functions for two classifiers, so four required functions produce six calls.

After implementing the required functions, run:

```bash
python main.py --completed
```

This flag fails if a required plotting call still raises `NotImplementedError`. Inspect the generated figures yourself. Check the axes, colors and explanations against the figures after running it.

## Task #1

Compare **at least two classifiers** for three species using two features. The starter supplies logistic regression and random forest. Keep the same training/validation split, feature coordinates and plotting limits when comparing them.

The inputs are petal length `x₃` and petal width `x₄`, in centimeters. `X[:, 0]` contains petal length and `X[:, 1]` contains petal width. The supplied stratified split uses 105 training rows and 45 validation rows. The scaler is fitted to the training rows and reused for validation and probe coordinates.

Complete these functions in `tasks.py`.

- `plot_regions(ax, xx, yy, region, X, y)` draws the predicted class regions and the observed flowers.
- `plot_probabilities(axes, xx, yy, probabilities, class_names)` draws one probability panel per species, with a common 0–1 scale and meaningful colorbars.

With the supplied pair of classifiers, the outputs are `outputs/logistic_regions.png`, `outputs/logistic_probabilities.png`, `outputs/forest_regions.png` and `outputs/forest_probabilities.png`. Compare both the visible prediction patterns and the validation results. Match probability columns to species using the model's class order.

[Lecture · slides 15–21](task-sources/Task-1.pdf) · [Open tasks.py](tasks.py)

## Task #2

Draw a 3D view of the binary classifier's decision boundary. Complete `plot_boundary_3d(ax, model, X, y)` with the observed flowers and the plane where `P(virginica) = 0.5`.

The feature order is sepal width `x₂`, petal length `x₃`, then petal width `x₄`, all in centimeters. The supplied binary model uses versicolor and virginica and is fitted to all 100 non-setosa flowers in raw units. Explain its geometry with these same three feature axes. Describe these outputs as views of the fitted model’s geometry.

The output is `outputs/boundary_3d.png`.

[Lecture · slides 22–24](task-sources/Task-2.pdf) · [Open tasks.py](tasks.py)

## Task #3

Show how the same binary classifier's probability changes throughout the three-feature space. Complete `plot_probability_3d(ax, model, X, y)`.

A colored 3D probe grid is one valid approach. Color each probe by a named species probability, label all three feature axes and use a fixed 0–1 probability scale. Probability slices may accompany the required 3D view. The binary model's `classes_` is `[1, 2]`, corresponding to versicolor and virginica, so read its probability columns in that order.

The output is `outputs/probability_3d.png`. Page 26 demonstrates an optional overlay combining the decision plane and probability probes.

[Lecture · slide 25](task-sources/Task-3.pdf) · [Open tasks.py](tasks.py) · [Read the supplied model and data pipeline](main.py)

## Task #4

Add an explained extension that helps the reader answer a question about the classifier. Examples include combining the 3D boundary and probability view, or replaying saved classifier states as an animation.

`draw_frame(ax, state, grid, shape, X, y)` is an optional hook for a saved-state extension. Choose the functions and output filenames appropriate to your own extension. Include its output and explain what you implemented and what it makes visible.

Include your extension output alongside the six core figures and identify your contribution in the report.

For a saved-state replay, use the [saved weights and biases](data/learning_states.npz) and [accuracy history](data/learning_history.csv). Each of the 301 rows in the history records one epoch. At epoch `e`, `weights[e]` has shape `(2, 3)` and `biases[e]` has shape `(3,)`. The states take standardized petal measurements in the order `[petal length, petal width]`. Use the scaler fitted on the supplied training split.

[Lecture · slides 27–29](task-sources/Task-4.pdf) · [Open tasks.py](tasks.py)

## Report and submission

Submit your implementation (upload a whole project to GitHub), the figures for Tasks #1–3 (shown in report), the output for Task #4 and a report connecting your explanations to those figures.

A strong report (<=8 pages) explains the axes, units and colors, states the evaluation setup, compares the classifiers, discusses an overlap or error, explains the 3D views and identifies the student's contribution. A synthetic probe is a chosen model input. The 3D model uses all 100 binary samples for fitting, while the 2D comparison evaluates the held-out 45 flowers.

Assessment remains **code 30 + report 70**.
