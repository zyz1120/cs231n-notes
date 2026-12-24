"""手写 kNN 距离计算 —— 练习文件

怎么用：
  1. 右键这个文件 → 打开方式 → 记事本
  2. 往下找到 3 个写着「diff = ...」这种的行，把 ... 换成真正的代码
  3. 按 Ctrl + S 保存
  4. 双击 run-practice.bat（或在 CS231n-2026 目录下运行 python practice_knn.py）
  5. 看到「全部正确」就说明你写对了

★★★ 最重要的一件事 ★★★
  以 # 开头的行，叫"注释"，是写给 人 看的，Python 会直接跳过，不执行。
  不带 # 的行，才是真正会跑的代码。

  所以下面那种「# 提示：……」的行，你一个字都不用改。
  要改的只有「diff = ...」这种不带 # 的行。

写错了也没关系，脚本会告诉你差多少。
"""

import numpy as np

# 造两组假数据。真实作业里每张图有 3072 个像素，
# 这里只用 4 个，方便你肉眼验证。
X_test = np.array([
    [1, 2, 3, 4],      # 第 0 张测试图
    [5, 6, 7, 8],      # 第 1 张测试图
], dtype=float)

X_train = np.array([
    [1, 2, 3, 5],      # 第 0 张训练图
    [0, 0, 0, 0],      # 第 1 张训练图
    [9, 9, 9, 9],      # 第 2 张训练图
], dtype=float)


def my_distance(a, b):
    """算 a 和 b 两个向量的距离。

    对应刚才那张图里的 4 步：相减 → 平方 → 加起来 → 开根号。

    a 和 b 都是一维数组，长度相同（这里是 4）。
    返回一个具体的数字。
    """
    # ---- 第 1 步：逐元素相减 ----
    # 提示：两个数组直接相减，用减号就行
    # ↓↓↓ 这一行是代码，你要改的就是它 ↓↓↓
    diff = a-b
    # ↑↑↑ 把上面那三个点换成代码 ↑↑↑

    # ---- 第 2、3 步：先平方，再全部加起来 ----
    # 提示：平方用 ** 2，求和用 np.sum( )
    # ↓↓↓ 这一行是代码，你要改的就是它 ↓↓↓
    total = np.sum(diff**2)
    # ↑↑↑ 把上面那三个点换成代码 ↑↑↑

    # ---- 第 4 步：开根号 ----
    # 提示：开根号用 np.sqrt( )
    # ↓↓↓ 这一行是代码，你要改的就是它 ↓↓↓
    dist = np.sqrt(total)
    # ↑↑↑ 把上面那三个点换成代码 ↑↑↑

    return dist


# ==========================================================
# 下面是判分用的，不用改，也别看
# ==========================================================

def correct_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


def main():
    print("=" * 52)
    print("  检查你的 my_distance 写得对不对")
    print("=" * 52)

    print("\n  a 和 b 分别长这样：")
    print("    测试图 0 =", X_test[0])
    print("    训练图 0 =", X_train[0])

    all_ok = True
    for i in range(len(X_test)):
        for j in range(len(X_train)):
            try:
                got = my_distance(X_test[i], X_train[j])
            except Exception as e:
                print("\n  [出错] 第 %d 张测试图 vs 第 %d 张训练图：%s" % (i, j, e))
                print("  提示：空还留着吗？3 个空都要填。")
                return
            if got is None or isinstance(got, type(Ellipsis)):
                print("\n  [没填] 第 %d 张测试图 vs 第 %d 张训练图 还没写" % (i, j))
                all_ok = False
                continue

            want = correct_distance(X_test[i], X_train[j])
            ok = abs(got - want) < 1e-9
            mark = "[OK]" if ok else "[错]"
            print("  %s  测试图 %d vs 训练图 %d   你算的=%.4f   正确=%.4f"
                  % (mark, i, j, got, want))
            if not ok:
                all_ok = False

    print()
    if all_ok:
        print("  " + "=" * 48)
        print("   全部正确！你已经会写 compute_distances_two_loops 了。")
        print("   " + "=" * 48)
        print("\n  下一步：这个函数套上双层 for 循环，就是作业第一题。")
        print("  去打开 k_nearest_neighbor.py，看第 84、85 行，")
        print("  你会发现跟你刚写的一模一样。")
    else:
        print("  还没全对。看看上面哪一行标了 [错]，再改改。")


if __name__ == "__main__":
    main()
