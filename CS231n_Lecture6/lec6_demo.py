# -*- coding: utf-8 -*-
"""
CS231n 第 6 讲《Training Neural Networks I》配套演示代码
=======================================================
六个模块一个文件，全部用 Python 自带功能实现，不需要装 numpy / torch。

运行方式（Windows 命令行里）：
    python lec6_demo.py

为什么要用"纯 Python"而不是 numpy？
    因为这样你能看清每一个数字是怎么算出来的。
    换成 numpy 后，同样的逻辑会被压缩成一两行，反而看不见原理。
"""

import math
import random

random.seed(42)          # 固定随机种子，保证你每次运行结果一样
LINE = "-" * 60


def dot(a, b):
    """点积：两串数字一对一相乘，再把结果全部加起来。

    例：dot([2, 3], [4, 5]) = 2*4 + 3*5 = 23
    神经网络里"一个神经元"干的事，本质就是这个。
    """
    return sum(x * y for x, y in zip(a, b))


def std_of(values):
    """标准差：衡量这堆数字"散得有多开"。
    全挤在一起 → 接近 0；四处乱飞 → 很大。
    """
    m = sum(values) / len(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


# ======================================================================
# 模块 1：激活函数
# ======================================================================
def part1_activation():
    print(LINE)
    print("模块 1  激活函数：为什么现在都用 ReLU")
    print(LINE)

    def sigmoid(x):
        # 把任何数字压到 0~1 之间，形状像一条 S
        return 1.0 / (1.0 + math.exp(-x))

    def relu(x):
        # 正数原样放行，负数一律归零
        return max(0.0, x)

    def leaky_relu(x, alpha=0.01):
        # 负数不完全归零，留一条很细的缝
        return x if x > 0 else alpha * x

    print("  输入      sigmoid        relu    leaky_relu")
    for x in (-10.0, -2.0, -0.5, 0.0, 0.5, 2.0, 10.0):
        print(f"  {x:6.1f} {sigmoid(x):12.8f} {relu(x):11.4f} {leaky_relu(x):13.6f}")

    print()
    print("  注意看 sigmoid 那列：输入 -10 输出只有 0.00005，基本贴死不动；")
    print("  输入 -2 也才 0.12。只有 -2 到 2 这一段，输出才跟着输入明显变化。")
    print("  两头这段推不动的区间，就叫饱和。")
    print()

    # --- 梯度消失的量化演示 ---
    # sigmoid 的导数 = s*(1-s)，它的最大值是 0.25（在输入为 0 时取到）
    print("  >>> 梯度消失到底多可怕：假设每层反向传播时乘 0.25")
    g = 1.0
    for layer in range(1, 11):
        g *= 0.25
        if layer in (1, 2, 5, 10):
            print(f"      过 {layer:2d} 层后，梯度只剩 {g:.3e}")

    print()
    print("  >>> ReLU 在正区间的导数是 1，乘多少次都不缩水")
    g = 1.0
    for _ in range(10):
        g *= 1.0
    print(f"      过 10 层后，梯度还是 {g:.3f}")
    print()
    print("  结论：ReLU 计算便宜 + 梯度不衰减，所以成了默认选择。")
    print("        代价是负数那边可能'死掉'（输出永远 0）。")


# ======================================================================
# 模块 2：数据预处理
# ======================================================================
def part2_preprocess():
    print(LINE)
    print("模块 2  数据预处理：减均值 + 除标准差")
    print(LINE)

    # 假装这是 6 个像素的亮度值，范围 0~255
    pixels = [12, 45, 78, 130, 200, 230]

    mean = sum(pixels) / len(pixels)
    std = std_of(pixels)

    print(f"  原始数据：{pixels}")
    print(f"  平均值 = {mean:.4f}，标准差 = {std:.4f}")
    print()

    # 第一步：每个数减掉平均值 —— 数据整体平移到 0 附近
    # 第二步：再除以标准差 —— 数据的"胖瘦"统一成 1
    normed = [(p - mean) / std for p in pixels]

    print(f"  处理后：  {[round(v, 4) for v in normed]}")
    print(f"  新平均值 = {sum(normed) / len(normed):.12f}")
    print(f"  新标准差 = {std_of(normed):.8f}")
    print()
    print("  为什么非要这么干？")
    print("  原始值 12~230，差距太大；权重稍微一动，输出就天翻地覆。")
    print("  统一到 0 附近、波动为 1 之后，训练就平稳多了。")
    print()
    print("  ⚠ 一个要命的细节：这里的 mean / std 必须只用训练集算！")
    print("    测试集的数据不能参与计算，否则等于提前偷看考卷。")


# ======================================================================
# 模块 3：权重初始化
# ======================================================================
def part3_init():
    print(LINE)
    print("模块 3  权重初始化：开局发牌决定生死")
    print(LINE)

    N_IN = 100        # 每层有 100 个输入
    N_NEURON = 200    # 每层有 200 个神经元

    def forward(scale, depth=8):
        """往前传 depth 层，每层记录输出的标准差。"""
        x = [1.0] * N_IN              # 假装输入全是 1
        record = []
        for _ in range(depth):
            out = []
            for _ in range(N_NEURON):
                # 每个神经元的权重：以 0 为中心、按 scale 撒开
                w = [random.gauss(0, scale) for _ in range(N_IN)]
                # 点积之后过 ReLU（ReLU 会砍掉约一半，所以要补偿）
                out.append(max(0.0, dot(w, x)))
            x = out                   # 这一层的输出，就是下一层的输入
            record.append(std_of(x))
        return record

    # 场景 A：全 0
    zeros = [dot([0.0] * N_IN, [1.0] * N_IN) for _ in range(5)]
    print(f"  【全 0 初始化】5 个神经元的输出：{zeros}")
    print("    → 全都一样。梯度也一样，最后 200 个神经元学成同一个东西，白搭。")
    print()

    # 场景 B/C/D：三种缩放
    for name, scale in [
        ("太小  scale=0.01", 0.01),
        ("He 初始化  scale=sqrt(2/100)", math.sqrt(2.0 / N_IN)),
        ("太大  scale=1.0", 1.0),
    ]:
        rec = forward(scale)
        print(f"  【{name}】")
        for layer in (1, 4, 8):
            print(f"      第 {layer} 层输出标准差 = {rec[layer - 1]:.6e}")
        print()

    print("  → 太小：第 8 层已经接近 0，信号彻底没了，后面学不动。")
    print("  → 太大：数值一路放大，最后溢出或饱和，也学不动。")
    print("  → He：每层标准差都稳在 1 附近，信号一路畅通。")
    print()
    print("  He 公式：scale = sqrt(2 / 输入个数)")
    print("  那个 2 是给 ReLU 的补偿 —— ReLU 砍掉一半，就得把方差乘回 2。")


# ======================================================================
# 模块 4：批归一化 BN
# ======================================================================
def part4_bn():
    print(LINE)
    print("模块 4  批归一化：每层自带一个'调平器'")
    print(LINE)

    # 一个 batch（5 个样本）在某个神经元上的输出值
    x = [3.2, -1.1, 5.5, 0.4, 2.8]

    m = sum(x) / len(x)
    v = sum((a - m) ** 2 for a in x) / len(x)

    # 标准化：减均值、除以标准差
    # 1e-5 是防止除以 0 的小保险
    out = [(a - m) / math.sqrt(v + 1e-5) for a in x]

    print(f"  BN 前：{x}")
    print(f"         平均值 {m:.4f}，标准差 {math.sqrt(v):.4f}")
    print()
    print(f"  BN 后：{[round(a, 6) for a in out]}")
    print(f"         平均值 {sum(out) / len(out):.12f}")
    print(f"         标准差 {std_of(out):.8f}   （略小于 1，因为加了 1e-5）")
    print()
    print("  BN 做完这一步，还会再乘一个可学习的 γ、加一个可学习的 β，")
    print("  让网络自己决定'要不要把尺度还原回去'。这步是给模型留后路。")
    print()
    print("  ⚠ 训练和测试用的统计量不一样：")
    print("     训练时 → 用当前这一批的均值和方差")
    print("     测试时 → 用训练过程中攒下来的滑动平均")
    print("     用错了，测试效果会莫名其妙变差，这是最经典的坑。")


# ======================================================================
# 模块 5：学习率
# ======================================================================
def part5_lr():
    print(LINE)
    print("模块 5  学习率：同一个任务，三种命运")
    print(LINE)
    print("  任务：拟合 5 个点，正确答案是 w = 2.0（也就是 y = 2x）")
    print("  模型：y = w * x，只有一个参数 w，从 0 开始猜")
    print()

    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    ys = [2.0, 4.0, 6.0, 8.0, 10.0]

    def train(lr, steps=15):
        w = 0.0
        losses = []
        for _ in range(steps):
            # 求梯度：loss 对 w 的导数（这一步就是"反向传播"的极简版）
            grad = 0.0
            for x, y in zip(xs, ys):
                grad += 2 * (w * x - y) * x
            grad /= len(xs)
            # 往梯度的反方向挪一小步，步子大小 = 学习率
            w -= lr * grad
            # 记录当前的 loss（错得有多离谱）
            loss = sum((w * x - y) ** 2 for x, y in zip(xs, ys)) / len(xs)
            losses.append(loss)
        return w, losses

    for lr in (0.001, 0.04, 0.1):
        w, losses = train(lr)
        shown = [round(v, 3) for v in losses[:6]]
        print(f"  学习率 {lr:<7} 走完 15 步：w = {w:16.4f}  loss = {losses[-1]:.3e}")
        print(f"           前 6 步的 loss：{shown}")
        print()

    print("  → 0.001：15 步才挪到 0.57，正确答案是 2.0，还差得远。步子太小。")
    print("  → 0.04 ：几步就贴住 2.0，loss 掉到几乎 0。刚刚好。")
    print("  → 0.1  ：来回弹，越弹越大，最后直接炸了。步子太大。")
    print()
    print("  所以调参第一优先级永远是学习率，不是网络结构。")
    print("  常用做法：先试 1e-2 / 1e-3 / 1e-4，找到能降的那一档再细化。")


# ======================================================================
# 模块 6：数据增强
# ======================================================================
def part6_augment():
    print(LINE)
    print("模块 6  数据增强：同一张图，变出无数张")
    print(LINE)

    # 用 5x5 的灰度图假装一张照片，每格代表一个像素（0 全黑，255 全白）
    img = [
        [200, 205, 195, 195, 205],
        [205, 160, 130, 130, 195],
        [195, 130, 100, 100, 160],
        [195, 130, 100, 110, 160],
        [210, 170, 150, 150, 200],
    ]

    def show(m, title):
        print(f"  {title}")
        for row in m:
            print("      " + " ".join(f"{v:3d}" for v in row))
        print()

    def hflip(m):
        # 水平翻转：把每一行倒过来读
        return [row[::-1] for row in m]

    def brighten(m, delta):
        # 整体调亮度：每个像素加同一个数，并且卡在 0~255 之间
        return [[max(0, min(255, v + delta)) for v in row] for row in m]

    show(img, "原图（标签：猫）")
    show(hflip(img), "水平翻转后（标签仍然是：猫）")
    show(brighten(img, 40), "亮度 +40 后（标签仍然是：猫）")

    print("  三张图的像素值完全不同，但答案都是'猫'。")
    print("  把它们一起喂给模型，模型就没法靠背像素蒙答案了。")
    print()
    print("  ⚠ 铁律：增强之后标签不能变。")
    print("    数字 6 水平翻转就变成 9 了 —— 这种图绝对不能翻，" )
    print("    否则等于你亲手把错误答案教给模型。")


def main():
    print()
    print("CS231n 第 6 讲 · 六个模块的可运行演示")
    print("（全部用 Python 自带功能，不需要任何第三方库）")
    print()
    part1_activation()
    part2_preprocess()
    part3_init()
    part4_bn()
    part5_lr()
    part6_augment()
    print(LINE)
    print("跑完了。想改哪个数字，直接改源码再运行一次，看结果怎么变。")
    print(LINE)


if __name__ == "__main__":
    main()
