"""Assignment 1 核心正确性测试（不依赖数据集）"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'a1', 'assignment1'))

import numpy as np
from cs231n.layers import *
from cs231n.gradient_check import eval_numerical_gradient_array, eval_numerical_gradient
from cs231n.classifiers.softmax import softmax_loss_naive, softmax_loss_vectorized
from cs231n.classifiers.fc_net import TwoLayerNet, FullyConnectedNet
from cs231n.optim import sgd_momentum, rmsprop, adam

np.random.seed(231)
ok_all = True

def check(name, cond, info=""):
    global ok_all
    print(("  [OK]   " if cond else "  [FAIL] ") + name + ("  " + info if info else ""))
    if not cond:
        ok_all = False

print("=" * 60)
print("1) affine / relu 梯度检查")
x = np.random.randn(10, 2, 3)
w = np.random.randn(6, 5)
b = np.random.randn(5)
dout = np.random.randn(10, 5)

out, cache = affine_forward(x, w, b)
check("affine_forward 形状", out.shape == (10, 5))

dx = eval_numerical_gradient_array(lambda x: affine_forward(x, w, b)[0], x, dout)
dw = eval_numerical_gradient_array(lambda w: affine_forward(x, w, b)[0], w, dout)
db = eval_numerical_gradient_array(lambda b: affine_forward(x, w, b)[0], b, dout)
dx_a, dw_a, db_a = affine_backward(dout, cache)
check("affine dx", np.max(np.abs(dx - dx_a)) < 1e-9)
check("affine dw", np.max(np.abs(dw - dw_a)) < 1e-9)
check("affine db", np.max(np.abs(db - db_a)) < 1e-9)

x = np.random.randn(10, 10)
dout = np.random.randn(*x.shape)
out, cache = relu_forward(x)
dx = eval_numerical_gradient_array(lambda x: relu_forward(x)[0], x, dout)
dx_a = relu_backward(dout, cache)
check("relu dx", np.max(np.abs(dx - dx_a)) < 1e-9)

print("=" * 60)
print("2) batch / layer / group normalization 梯度检查")
x = np.random.randn(8, 6)
gamma = np.random.randn(6)
beta = np.random.randn(6)
dout = np.random.randn(8, 6)
bn_param = {"mode": "train", "momentum": 0.9}
out, cache = batchnorm_forward(x, gamma, beta, bn_param)

dx = eval_numerical_gradient_array(
    lambda x: batchnorm_forward(x, gamma, beta, {"mode": "train", "momentum": 0.9})[0], x, dout)
dgamma = eval_numerical_gradient_array(
    lambda g: batchnorm_forward(x, g, beta, {"mode": "train", "momentum": 0.9})[0], gamma, dout)
dbeta = eval_numerical_gradient_array(
    lambda be: batchnorm_forward(x, gamma, be, {"mode": "train", "momentum": 0.9})[0], beta, dout)

dx_a, dg_a, db_a = batchnorm_backward(dout, cache)
check("batchnorm dx", np.max(np.abs(dx - dx_a)) < 1e-6, f"diff={np.max(np.abs(dx-dx_a)):.2e}")
check("batchnorm dgamma", np.max(np.abs(dgamma - dg_a)) < 1e-6)
check("batchnorm dbeta", np.max(np.abs(dbeta - db_a)) < 1e-6)

dx_a2, dg_a2, db_a2 = batchnorm_backward_alt(dout, cache)
check("batchnorm_alt 与数值梯度一致", np.max(np.abs(dx - dx_a2)) < 1e-6)
check("batchnorm_alt 与基础版一致", np.max(np.abs(dx_a - dx_a2)) < 1e-8)

ln_param = {}
out, cache = layernorm_forward(x, gamma, beta, ln_param)
dx = eval_numerical_gradient_array(lambda x: layernorm_forward(x, gamma, beta, {})[0], x, dout)
dgamma = eval_numerical_gradient_array(lambda g: layernorm_forward(x, g, beta, {})[0], gamma, dout)
dbeta = eval_numerical_gradient_array(lambda be: layernorm_forward(x, gamma, be, {})[0], beta, dout)
dx_a, dg_a, db_a = layernorm_backward(dout, cache)
check("layernorm dx", np.max(np.abs(dx - dx_a)) < 1e-6, f"diff={np.max(np.abs(dx-dx_a)):.2e}")
check("layernorm dgamma", np.max(np.abs(dgamma - dg_a)) < 1e-6)
check("layernorm dbeta", np.max(np.abs(dbeta - db_a)) < 1e-6)

# group norm
N, C, H, W = 2, 4, 3, 3
x4 = np.random.randn(N, C, H, W)
gamma4 = np.random.randn(1, C, 1, 1)
beta4 = np.random.randn(1, C, 1, 1)
dout4 = np.random.randn(N, C, H, W)
out, cache = spatial_groupnorm_forward(x4, gamma4, beta4, G=2, gn_param={})
dx = eval_numerical_gradient_array(lambda x: spatial_groupnorm_forward(x, gamma4, beta4, 2, {})[0], x4, dout4)
dgamma = eval_numerical_gradient_array(lambda g: spatial_groupnorm_forward(x4, g, beta4, 2, {})[0], gamma4, dout4)
dbeta = eval_numerical_gradient_array(lambda be: spatial_groupnorm_forward(x4, gamma4, be, 2, {})[0], beta4, dout4)
dx_a, dg_a, db_a = spatial_groupnorm_backward(dout4, cache)
check("groupnorm dx", np.max(np.abs(dx - dx_a)) < 1e-6, f"diff={np.max(np.abs(dx-dx_a)):.2e}")
check("groupnorm dgamma", np.max(np.abs(dgamma - dg_a)) < 1e-6)
check("groupnorm dbeta", np.max(np.abs(dbeta - db_a)) < 1e-6)

print("=" * 60)
print("3) dropout 梯度检查")
x = np.random.randn(10, 10)
dout = np.random.randn(*x.shape)
dp = {"mode": "train", "p": 0.6, "seed": 123}
out, cache = dropout_forward(x, dp)
dx = eval_numerical_gradient_array(lambda x: dropout_forward(x, dp)[0], x, dout)
dx_a = dropout_backward(dout, cache)
check("dropout dx", np.max(np.abs(dx - dx_a)) < 1e-8)
check("dropout 保留比例合理", abs(np.mean(cache[1] > 0) - 0.6) < 0.15,
      f"实际保留率={np.mean(cache[1] > 0):.2f}")
out_test, _ = dropout_forward(x, {"mode": "test", "p": 0.6})
check("dropout 测试模式原样输出", np.allclose(out_test, x))

print("=" * 60)
print("4) 卷积 / 池化 梯度检查")
x = np.random.randn(2, 3, 4, 4)
w = np.random.randn(3, 3, 2, 2)
b = np.random.randn(3)
dout = np.random.randn(2, 3, 5, 5)
cp = {"stride": 1, "pad": 1}
out, cache = conv_forward_naive(x, w, b, cp)
dx = eval_numerical_gradient_array(lambda x: conv_forward_naive(x, w, b, cp)[0], x, dout)
dw = eval_numerical_gradient_array(lambda w: conv_forward_naive(x, w, b, cp)[0], w, dout)
db = eval_numerical_gradient_array(lambda b: conv_forward_naive(x, w, b, cp)[0], b, dout)
dx_a, dw_a, db_a = conv_backward_naive(dout, cache)
check("conv 输出形状", out.shape == (2, 3, 5, 5), str(out.shape))
check("conv dx", np.max(np.abs(dx - dx_a)) < 1e-8)
check("conv dw", np.max(np.abs(dw - dw_a)) < 1e-8)
check("conv db", np.max(np.abs(db - db_a)) < 1e-8)

x = np.random.randn(2, 3, 4, 4)
dout = np.random.randn(2, 3, 2, 2)
pp = {"pool_height": 2, "pool_width": 2, "stride": 2}
out, cache = max_pool_forward_naive(x, pp)
dx = eval_numerical_gradient_array(lambda x: max_pool_forward_naive(x, pp)[0], x, dout)
dx_a = max_pool_backward_naive(dout, cache)
check("maxpool dx", np.max(np.abs(dx - dx_a)) < 1e-8)

print("=" * 60)
print("5) spatial batchnorm 与普通 batchnorm 结果一致")
x4 = np.random.randn(2, 3, 4, 4)
g = np.random.randn(3)
be = np.random.randn(3)
bnp = {"mode": "train"}
out, cache = spatial_batchnorm_forward(x4, g, be, bnp)
# 手算：对每个通道统计
manual = (x4 - x4.mean(axis=(0, 2, 3), keepdims=True)) / np.sqrt(x4.var(axis=(0, 2, 3), keepdims=True) + 1e-5)
manual = g.reshape(1, 3, 1, 1) * manual + be.reshape(1, 3, 1, 1)
check("spatial bn 前向", np.max(np.abs(out - manual)) < 1e-8)
dout4 = np.random.randn(*x4.shape)
dx, dg, dbe = spatial_batchnorm_backward(dout4, cache)
check("spatial bn 梯度形状", dx.shape == x4.shape and dg.shape == (3,) and dbe.shape == (3,))

print("=" * 60)
print("6) softmax loss 与梯度")
W = np.random.randn(10, 3) * 0.001
X = np.random.randn(20, 10)
y = np.random.randint(3, size=20)

loss_n, dW_n = softmax_loss_naive(W, X, y, 0.0)
loss_v, dW_v = softmax_loss_vectorized(W, X, y, 0.0)
check("softmax 两种实现 loss 一致", abs(loss_n - loss_v) < 1e-12, f"{loss_n:.6f} vs {loss_v:.6f}")
check("softmax 两种实现梯度一致", np.max(np.abs(dW_n - dW_v)) < 1e-10)

dW_num = eval_numerical_gradient(lambda W: softmax_loss_vectorized(W, X, y, 0.0)[0], W, verbose=False)
check("softmax 梯度与数值梯度一致", np.max(np.abs(dW_v - dW_num)) < 1e-7,
      f"diff={np.max(np.abs(dW_v-dW_num)):.2e}")

print("=" * 60)
print("7) TwoLayerNet 梯度检查")
X = np.random.randn(4, 10)
y = np.random.randint(5, size=4)
model = TwoLayerNet(input_dim=10, hidden_dim=7, num_classes=5, weight_scale=5e-2, reg=0.3)
loss, grads = model.loss(X, y)
for name in sorted(grads):
    f = lambda _: model.loss(X, y)[0]
    grad_num = eval_numerical_gradient(f, model.params[name], verbose=False, h=1e-5)
    err = np.max(np.abs(grad_num - grads[name]) / max(1e-8, np.max(np.abs(grad_num)) + np.max(np.abs(grads[name]))))
    check(f"TwoLayerNet {name} 相对误差", err < 1e-6, f"err={err:.2e}")

print("=" * 60)
print("8) FullyConnectedNet 梯度检查（含 norm / dropout）")
for norm in [None, "batchnorm", "layernorm"]:
    for dp_ratio in [1, 0.7]:
        model = FullyConnectedNet(
            [6, 6], input_dim=10, num_classes=5, dropout_keep_ratio=dp_ratio,
            normalization=norm, reg=0.2, weight_scale=5e-2, dtype=np.float64, seed=123,
        )
        loss, grads = model.loss(X, y)
        worst = 0.0
        for name in sorted(grads):
            f = lambda _: model.loss(X, y)[0]
            grad_num = eval_numerical_gradient(f, model.params[name], verbose=False, h=1e-5)
            rel = np.max(np.abs(grad_num - grads[name]) /
                         np.maximum(1e-8, np.abs(grad_num) + np.abs(grads[name])))
            worst = max(worst, rel)
        check(f"FCNet norm={norm} dropout={dp_ratio}", worst < 1e-5, f"最差相对误差={worst:.2e}")

print("=" * 60)
print("9) 优化器更新公式")
w = np.array([1.0, 2.0])
dw = np.array([0.1, 0.2])
cfg = {"learning_rate": 0.1, "momentum": 0.9}
w1, cfg = sgd_momentum(w.copy(), dw, cfg)
check("momentum 第一步", np.allclose(w1, [0.99, 1.98]), str(w1))
w2, cfg = sgd_momentum(w1.copy(), dw, cfg)
# 手算：v2 = 0.9*(-0.01) - 0.1*0.1 = -0.019，w2 = 0.99 - 0.019 = 0.971
check("momentum 累积惯性", np.allclose(w2, [0.971, 1.942], atol=1e-9), str(w2))

cfg = {"learning_rate": 0.1}
w1, cfg = rmsprop(w.copy(), dw, cfg)
# 手算：cache = (1-0.99)*dw^2 = 0.01*dw^2，步长 = lr*dw/(sqrt(cache)+eps)
expect = w - 0.1 * dw / (np.sqrt(0.01 * dw ** 2) + 1e-8)
check("rmsprop 第一步", np.allclose(w1, expect, atol=1e-6), str(w1))

cfg = {"learning_rate": 0.1}
w1, cfg = adam(w.copy(), dw, cfg)
check("adam 第一步（偏差修正后≈按符号走）", np.allclose(w1, w - 0.1 * np.sign(dw), atol=1e-3),
      str(w1))

print("=" * 60)
print("全部通过" if ok_all else "有失败项，需要检查")
sys.exit(0 if ok_all else 1)
