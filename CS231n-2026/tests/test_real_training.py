"""用真实 CIFAR-10 数据做端到端验证。

前面 tests/test_a*.py 验证的是"梯度公式对不对"（用小规模随机数据）。
这个脚本验证的是"整套流程跑通后，准确率能不能达到作业要求"——
这才是真正证明代码可用的标准。

跑法（在 CS231n-2026 目录下）：
    .venv/Scripts/python.exe tests/test_real_training.py
"""

import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "a1", "assignment1"))

import numpy as np
from cs231n.classifiers.linear_classifier import Softmax
from cs231n.classifiers.fc_net import TwoLayerNet
from cs231n.solver import Solver
from cs231n.data_utils import get_CIFAR10_data


def load():
    data = get_CIFAR10_data(num_training=49000, num_validation=1000, num_test=1000)
    # 线性分类器只认 (N, D) 的扁平输入，所以把 (N,3,32,32) 拉平
    for k in ["X_train", "X_val", "X_test"]:
        data[k + "_flat"] = np.reshape(data[k], (data[k].shape[0], -1))
    return data


def test_softmax():
    print("\n[1] Softmax 线性分类器（作业要求验证集 >36%）")
    data = load()
    Xtr, ytr = data["X_train_flat"], data["y_train"]
    Xva, yva = data["X_val_flat"], data["y_val"]
    Xte, yte = data["X_test_flat"], data["y_test"]
    best_val, best_params, best_model = -1, None, None

    for lr in [1e-7, 5e-7, 1e-6]:
        for reg in [1e4, 2.5e4]:
            clf = Softmax()
            t0 = time.time()
            clf.train(Xtr, ytr,
                      learning_rate=lr, reg=reg,
                      num_iters=1500, batch_size=200, verbose=False)
            val = np.mean(clf.predict(Xva) == yva)
            print("    lr=%-6g reg=%-7g 验证准确率=%.4f  (%.0fs)"
                  % (lr, reg, val, time.time() - t0))
            if val > best_val:
                best_val, best_params, best_model = val, (lr, reg), clf

    test_acc = np.mean(best_model.predict(Xte) == yte)
    print("    最佳: lr=%g reg=%g -> 验证 %.4f / 测试 %.4f"
          % (best_params[0], best_params[1], best_val, test_acc))
    ok = best_val > 0.36
    print("    %s 要求 >0.36，实际 %.4f" % ("[通过]" if ok else "[未达标]", best_val))
    return ok


def test_two_layer_net():
    print("\n[2] 两层神经网络（作业要求验证集 >48%）")
    data = load()
    best_val, best_cfg, best_model = -1, None, None

    for hidden in [256]:
        for lr in [1e-3, 2e-3]:
            for reg in [0.1, 0.25]:
                model = TwoLayerNet(hidden_dim=hidden, weight_scale=1e-3, reg=reg)
                solver = Solver(
                    model, data,
                    update_rule="sgd",
                    optim_config={"learning_rate": lr},
                    lr_decay=0.95,
                    num_epochs=8,
                    batch_size=200,
                    verbose=False,
                )
                t0 = time.time()
                solver.train()
                val = solver.best_val_acc
                print("    hidden=%-4d lr=%-6g reg=%-5g 验证准确率=%.4f  (%.0fs)"
                      % (hidden, lr, reg, val, time.time() - t0))
                if val > best_val:
                    best_val, best_cfg, best_model = val, (hidden, lr, reg), model

    scores = best_model.loss(data["X_test"])       # y=None 时返回分数
    test_acc = np.mean(np.argmax(scores, axis=1) == data["y_test"])
    print("    最佳: hidden=%d lr=%g reg=%g -> 验证 %.4f / 测试 %.4f"
          % (best_cfg[0], best_cfg[1], best_cfg[2], best_val, test_acc))
    ok = best_val > 0.48
    print("    %s 要求 >0.48，实际 %.4f" % ("[通过]" if ok else "[未达标]", best_val))
    return ok


if __name__ == "__main__":
    results = []
    results.append(("Softmax", test_softmax()))
    results.append(("两层网络", test_two_layer_net()))
    print("\n" + "=" * 55)
    for name, ok in results:
        print("  %-10s %s" % (name, "通过" if ok else "未达标"))
    print("=" * 55)
