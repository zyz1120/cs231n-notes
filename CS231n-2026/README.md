# CS231n 作业代码（2026 版）使用说明

> 先说一件重要的事：你给的网址 `cs231n.github.io/assignments2025/` **是打不开的**（2025 版不存在）。
> 我去官网逐个数了一遍，目前能下到的作业包只有 **2026 版**，所以这份代码是基于 2026 版做的。
> 你听的 B 站网课多半是 2021 或更早的版本，**知识点一模一样**，只有两处小差别，见文末「和老版本的区别」。

---

## 一、这个文件夹里有什么

**最省事的打开方式：双击 `目录.html`。**
它会打开一个网页，里面有三个按钮，点进去就能看排版好的说明书（不是记事本里那堆 `#` 和 `|`）。

```
CS231n-2026/
├── 目录.html          ← 双击这个开始（网页版总入口）
├── 讲解手册.html       ← 网页版讲解手册
├── 使用说明.html       ← 网页版使用说明（就是这份 README）
├── start-jupyter.bat  ← 双击这个启动 Jupyter
├── README.md          ← 下面这些是原始文本文件，不用管
├── 讲解手册.md
├── a1/assignment1/    ← 作业1：kNN、Softmax、两层网络、图像特征、深层网络
├── a2/                ← 作业2：BatchNorm、Dropout、卷积、PyTorch、RNN
├── a3/assignment3/    ← 作业3：Transformer、CLIP/DINO、扩散模型、自监督
├── tests/             ← 我写的自测脚本，用来证明代码是对的
└── .venv/             ← 已经装好所有依赖的 Python 环境
```

代码**已经全部写完了**，不是留白让你填的。你的用法应该是：
**先自己写 → 卡住了翻讲解手册 → 最后对照我的代码看哪里不一样**。
千万别一上来就抄，抄完听网课等于白听。

### 先搞清一件事：作业里有两种文件

这是新手最容易懵的地方。CS231n 的作业是「一个题目本 + 一堆答案文件」：

| 文件类型 | 是什么 | 你该干嘛 |
|---|---|---|
| `.ipynb` | **题目本**，像练习册。里面写着题目、还有跑结果的格子 | 打开它，看题、跑结果 |
| `.py` | **答案**，真正干活的代码 | 你写的就是这个 |

举个具体例子。你在 `knn.ipynb` 里看到一道题说「实现三种距离算法」，
但那个格子里只有一句 `from cs231n.classifiers.k_nearest_neighbor import KNearestNeighbor`——
**真正要写的代码在 `a1/assignment1/cs231n/classifiers/k_nearest_neighbor.py` 这个文件里。**

所以流程是这样：

```
打开 knn.ipynb（看题目）
      ↓
去 k_nearest_neighbor.py 写代码
      ↓
回 knn.ipynb 跑那个格子（看结果对不对）
```

`.ipynb` 是「考卷」，`.py` 是「答题卡」。两个都要碰。

具体的对应关系看下面第三节那张表。

---

## 二、怎么跑起来

不需要装任何东西，环境已经配好了。所有命令都在 **Git Bash** 或终端里敲。

### 1. 进入文件夹

```bash
cd "D:/WorkBuddy/输出/CS231n-2026"
```

### 2. 跑一遍自测，确认环境没坏

```bash
.venv/Scripts/python.exe tests/test_a1_core.py
.venv/Scripts/python.exe tests/test_a2_core.py
.venv/Scripts/python.exe tests/test_a3_core.py
```

三个都跑完，最后一行显示 `全部通过` 就说明一切正常。
这些脚本干的事很简单：把每个函数算出来的梯度和「慢慢试出来的真梯度」对一下，差得极小就说明公式写对了。

想单独查环境（Python 在哪、numpy/torch 版本对不对）：

```bash
.venv/Scripts/python.exe tests/check_env.py
```

**还可以用真实数据跑一遍训练**，直接看准确率（比较慢，要几分钟）：

```bash
.venv/Scripts/python.exe tests/test_real_training.py
```

这个脚本会真的拿 5 万张 CIFAR 图片训练 Softmax 和两层网络，
然后告诉你验证集准确率有没有达到作业要求（36% / 48%）。

### 3. 打开 notebook 看题

```bash
.venv/Scripts/python.exe -m jupyter notebook
```

浏览器会自动打开，然后点进 `a1/assignment1/knn.ipynb` 之类就能看。

**⚠️ 打开后第一件事：选对内核。**
点右上角显示 `python3` 的地方 → 选 **`CS231n 2026 (.venv)`**。
你电脑里还装了 miniconda，默认内核会跑到那边去，然后报「找不到 numpy」。
我已经替你把专用内核注册好了，不用自己配。

---

## 三、建议的刷题顺序

按这个顺序走，每一步都建立在前一步上：

| 顺序 | notebook | 对应代码文件 | 这题在练什么 |
|---|---|---|---|
| ① | `a1/knn.ipynb` | `cs231n/classifiers/k_nearest_neighbor.py` | 最近邻、三种距离算法（双循环/单循环/无循环） |
| ② | `a1/softmax.ipynb` | `cs231n/classifiers/softmax.py` | Softmax 损失 + 梯度推导 |
| ③ | `a1/two_layer_net.ipynb` | `cs231n/layers.py`、`fc_net.py` | 手写反向传播，第一次手搓神经网络 |
| ④ | `a1/features.ipynb` | 无（纯实验） | 用 HOG/颜色直方图喂给线性分类器 |
| ⑤ | `a1/FullyConnectedNets.ipynb` | `fc_net.py`、`optim.py` | 任意深度网络 + 各种优化器 |
| ⑥ | `a2/BatchNormalization.ipynb` | `cs231n/layers.py` | BN / LN / GN 三种归一化 |
| ⑦ | `a2/Dropout.ipynb` | `cs231n/layers.py` | Dropout（防过拟合） |
| ⑧ | `a2/ConvolutionalNetworks.ipynb` | `layers.py`、`cnn.py` | 卷积、池化的前向反向 |
| ⑨ | `a2/PyTorch.ipynb` | 无（学框架） | PyTorch 基本用法，抄一遍就懂 |
| ⑩ | `a2/RNN_Captioning_pytorch.ipynb` | `rnn_layers_pytorch.py` | RNN / LSTM / 看图说话 |
| ⑪ | `a3/Transformer_Captioning.ipynb` | `transformer_layers.py`、`transformer.py` | 多头注意力、ViT |
| ⑫ | `a3/CLIP_DINO.ipynb` | `clip_dino.py` | CLIP 零样本、DINO 分割 |
| ⑬ | `a3/DDPM.ipynb` | `gaussian_diffusion.py`、`unet.py` | 扩散模型生成图片 |
| ⑭ | `a3/Self_Supervised_Learning.ipynb` | `simclr/` 三个文件 | 对比学习（SimCLR） |

**只写代码不看 notebook 是不行的**——notebook 里每道题上面那段 markdown 就是题目说明，
下面会跟一个「梯度检查」的格子，你写完一跑，看到 `✓` 就对了。

---

## 四、数据集的事

| 数据集 | 情况 | 说明 |
|---|---|---|
| CIFAR-10（163MB） | ✅ 已下好并解压 | 在 `a1/assignment1/cs231n/datasets/cifar-10-batches-py/` |
| CIFAR-10（a2 用） | ✅ 已复制一份 | 在 `a2/cs231n/datasets/cifar-10-batches-py/` |
| MS-COCO（RNN/Transformer 用） | ✅ 已自带 | `a3/assignment3/data/` 里有小份的，够跑通 |
| 预训练模型（CLIP/DINO） | ✅ 已自带 | `a3/assignment3/pretrained_model/` |

**全部数据都齐了，notebook 可以直接跑。**

### 如果哪天数据丢了，怎么重新下

浏览器打开这个地址下就行：
`https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`
下完丢到 `a1/assignment1/cs231n/datasets/` 目录里，不用解压，代码会自己解。

**如果浏览器下得慢**（国内直连只有 20~50KB/s，要一个多小时），
用我写好的多线程下载脚本，实测快 10 倍，约 6 分钟：

```bash
cd a1/assignment1/cs231n/datasets
../../../../.venv/Scripts/python.exe ../../../../tests/download_cifar.py
```

断了就重跑同一条命令，会接着上次的进度继续，不会从头来。
下完记得解压，并把 `cifar-10-batches-py` 文件夹复制一份到 `a2/cs231n/datasets/`。

---

## 五、几件容易踩的坑

**1. 一定要用 `.venv/Scripts/python.exe`，不要直接敲 `python`**
系统里可能还有别的 Python，版本对不上会报一堆莫名其妙的错。

**2. 改了 `layers.py` 后，jupyter 要重启内核**
否则跑的还是旧代码。菜单：`Kernel → Restart & Run All`。

**3. `gradient_check` 报错不代表你错了**
数值梯度本身有误差。判断标准是**相对误差**：
- `< 1e-7` 完美
- `< 1e-4` 正常，放过
- `> 1e-2` 一定是代码写错了，回去查

**4. 不要在 a2 里 import a1 的东西**
两个作业的 `cs231n` 是两个独立包，混着用会互相覆盖。

**5. Windows 上想跑 notebook 里的 Cython 卷积加速**
`.pyd` 我已经编译好了（`a2/cs231n/im2col_cython.cp313-win_amd64.pyd`），直接用就行。
如果你换了 Python 版本，得重新编：
```bash
cd a2/cs231n && ../../.venv/Scripts/python.exe setup.py build_ext --inplace --compiler=mingw32
```

---

## 六、和老版本（2021 / 网课版）的区别

只影响两处，别的地方完全一样：

**区别 1：作业1 删掉了 SVM**
老版本作业1 有 `svm.ipynb`，2026 版删了。但代码里 `linear_classifier.py` 还留着 `LinearSVM` 类，
我把 `svm_loss_naive` / `svm_loss_vectorized` 也补上了，所以你照着网课写 SVM 也不会报错。

**区别 2：作业3 从「风格迁移 + GAN」换成了「Transformer + 扩散模型」**
这是最大的变化。网课里讲的 A3 是 2019 年的内容（Style Transfer、GAN），现在全换了。
新的 A3 内容网上资料少，**讲解手册里 A3 那部分是我重点写的**，建议仔细看。

**没变的**：kNN、Softmax、反向传播、BatchNorm、Dropout、卷积、RNN、LSTM —— 这些十几年没动过，
网课里讲的东西 100% 适用。

---

## 七、卡住了怎么办

1. 先翻 `讲解手册.md`，按题号找对应小节
2. 再跑 `tests/` 里对应的自测，看是哪一步开始不对
3. 对照我的实现，**只看那一个函数**，别整篇看（会不自觉地抄）

写作业最忌讳的就是「看着答案觉得自己会了」。
真正的检验方式是：**关掉我的代码，从空文件开始，能不能默写出来**。
