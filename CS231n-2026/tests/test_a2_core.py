"""Assignment 2 核心正确性测试"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'a2'))

import numpy as np
import torch

from cs231n.layers import *
from cs231n.classifiers.fc_net import FullyConnectedNet
from cs231n.classifiers.cnn import ThreeLayerConvNet
from cs231n.rnn_layers_pytorch import (
    rnn_step_forward, rnn_forward, word_embedding_forward,
    lstm_step_forward, lstm_forward,
)
from cs231n.classifiers.rnn_pytorch import CaptioningRNN
from cs231n.optim import sgd_momentum, rmsprop, adam
from cs231n.gradient_check import eval_numerical_gradient, eval_numerical_gradient_array

np.random.seed(231)
torch.manual_seed(231)
ok_all = True

def check(name, cond, info=""):
    global ok_all
    print(("  [OK]   " if cond else "  [FAIL] ") + name + ("  " + info if info else ""))
    if not cond:
        ok_all = False

print("=" * 60)
print("1) A2 layers 抽查（affine / softmax / conv / groupnorm）")
x = np.random.randn(10, 2, 3); w = np.random.randn(6, 5); b = np.random.randn(5)
dout = np.random.randn(10, 5)
out, cache = affine_forward(x, w, b)
dx = eval_numerical_gradient_array(lambda x: affine_forward(x, w, b)[0], x, dout)
dx_a, dw_a, db_a = affine_backward(dout, cache)
check("affine dx", np.max(np.abs(dx - dx_a)) < 1e-9)

xs = np.random.randn(20, 10)
ys = np.random.randint(10, size=20)
loss, dxs = softmax_loss(xs, ys)
dx_num = eval_numerical_gradient(lambda v: softmax_loss(v, ys)[0], xs, verbose=False)
check("softmax_loss dx", np.max(np.abs(dxs - dx_num)) < 1e-8)

x4 = np.random.randn(2, 3, 4, 4); w4 = np.random.randn(3, 3, 2, 2); b4 = np.random.randn(3)
dout4 = np.random.randn(2, 3, 3, 3)
cp = {"stride": 1, "pad": 0}
out, cache = conv_forward_naive(x4, w4, b4, cp)
dx = eval_numerical_gradient_array(lambda x: conv_forward_naive(x, w4, b4, cp)[0], x4, dout4)
dw = eval_numerical_gradient_array(lambda w: conv_forward_naive(x4, w, b4, cp)[0], w4, dout4)
dx_a, dw_a, db_a = conv_backward_naive(dout4, cache)
check("conv dx (A2)", np.max(np.abs(dx - dx_a)) < 1e-8)
check("conv dw (A2)", np.max(np.abs(dw - dw_a)) < 1e-8)

print("=" * 60)
print("2) FullyConnectedNet 梯度检查")
X = np.random.randn(4, 10); y = np.random.randint(5, size=4)
for norm in [None, "batchnorm", "layernorm"]:
    model = FullyConnectedNet([6, 6], input_dim=10, num_classes=5,
                              normalization=norm, reg=0.2, weight_scale=5e-2,
                              dtype=np.float64, seed=123)
    loss, grads = model.loss(X, y)
    worst = 0.0
    for name in sorted(grads):
        f = lambda _: model.loss(X, y)[0]
        gn = eval_numerical_gradient(f, model.params[name], verbose=False, h=1e-5)
        rel = np.max(np.abs(gn - grads[name]) / np.maximum(1e-8, np.abs(gn) + np.abs(grads[name])))
        worst = max(worst, rel)
    check(f"FCNet norm={norm}", worst < 1e-5, f"最差={worst:.2e}")

print("=" * 60)
print("3) ThreeLayerConvNet 梯度检查（含 conv+pool）")
np.random.seed(1)          # 固定一个测试起点，保证结果可复现
Xc = np.random.randn(2, 3, 8, 8)
yc = np.random.randint(10, size=2)
model = ThreeLayerConvNet(input_dim=(3, 8, 8), num_filters=3, filter_size=3,
                          hidden_dim=7, num_classes=10, weight_scale=1e-2,
                          reg=0.1, dtype=np.float64)
loss, grads = model.loss(Xc, yc)
worst = 0.0
worst_name = ""
for name in sorted(grads):
    f = lambda _: model.loss(Xc, yc)[0]
    gn = eval_numerical_gradient(f, model.params[name], verbose=False, h=1e-5)
    rel = np.max(np.abs(gn - grads[name]) / np.maximum(1e-8, np.abs(gn) + np.abs(grads[name])))
    if rel > worst:
        worst, worst_name = rel, name
check("CNN 梯度检查", worst < 1e-4, f"最差={worst:.2e} ({worst_name})")

print("=" * 60)
print("4) RNN / LSTM 前向与手算对照")
N, D, H, T = 3, 4, 5, 6
x = np.random.randn(N, D)
prev_h = np.random.randn(N, H)
Wx = np.random.randn(D, H)
Wh = np.random.randn(H, H)
b = np.random.randn(H)

# numpy 手算参考
ref_1 = np.tanh(x @ Wx + prev_h @ Wh + b)
got = rnn_step_forward(torch.tensor(x), torch.tensor(prev_h),
                       torch.tensor(Wx), torch.tensor(Wh), torch.tensor(b)).numpy()
check("rnn_step_forward", np.max(np.abs(ref_1 - got)) < 1e-6,
      f"diff={np.max(np.abs(ref_1-got)):.2e}")

xs = np.random.randn(N, T, D)
h0 = np.random.randn(N, H)
ref_seq = np.zeros((N, T, H))
prev = h0
for t in range(T):
    prev = np.tanh(xs[:, t, :] @ Wx + prev @ Wh + b)
    ref_seq[:, t, :] = prev
got_seq = rnn_forward(torch.tensor(xs), torch.tensor(h0), torch.tensor(Wx),
                      torch.tensor(Wh), torch.tensor(b)).numpy()
check("rnn_forward 序列", np.max(np.abs(ref_seq - got_seq)) < 1e-6)

# word embedding
V = 8
Wemb = np.random.randn(V, D)
idx = np.random.randint(V, size=(N, T))
got_emb = word_embedding_forward(torch.tensor(idx), torch.tensor(Wemb)).numpy()
check("word_embedding_forward", np.allclose(got_emb, Wemb[idx]))

# LSTM 手算
prev_c = np.random.randn(N, H)
Wx4 = np.random.randn(D, 4 * H)
Wh4 = np.random.randn(H, 4 * H)
b4 = np.random.randn(4 * H)
a = x @ Wx4 + prev_h @ Wh4 + b4
sig = lambda z: 1 / (1 + np.exp(-z))
i = sig(a[:, :H]); f = sig(a[:, H:2*H]); o = sig(a[:, 2*H:3*H]); g = np.tanh(a[:, 3*H:])
ref_c = f * prev_c + i * g
ref_h = o * np.tanh(ref_c)
got_h, got_c = lstm_step_forward(torch.tensor(x), torch.tensor(prev_h),
                                 torch.tensor(prev_c), torch.tensor(Wx4),
                                 torch.tensor(Wh4), torch.tensor(b4))
check("lstm_step_forward h", np.max(np.abs(ref_h - got_h.numpy())) < 1e-6,
      f"diff={np.max(np.abs(ref_h-got_h.numpy())):.2e}")
check("lstm_step_forward c", np.max(np.abs(ref_c - got_c.numpy())) < 1e-6)

ref_seq2 = np.zeros((N, T, H))
prev_hh, prev_cc = h0, np.zeros((N, H))
for t in range(T):
    aa = xs[:, t, :] @ Wx4 + prev_hh @ Wh4 + b4
    ii = sig(aa[:, :H]); ff = sig(aa[:, H:2*H]); oo = sig(aa[:, 2*H:3*H]); gg = np.tanh(aa[:, 3*H:])
    prev_cc = ff * prev_cc + ii * gg
    prev_hh = oo * np.tanh(prev_cc)
    ref_seq2[:, t, :] = prev_hh
got_seq2 = lstm_forward(torch.tensor(xs), torch.tensor(h0), torch.tensor(Wx4),
                        torch.tensor(Wh4), torch.tensor(b4)).numpy()
check("lstm_forward 序列", np.max(np.abs(ref_seq2 - got_seq2)) < 1e-6)

print("=" * 60)
print("5) CaptioningRNN loss 与 sample 可用性")
word_to_idx = {"<NULL>": 0, "<START>": 1, "<END>": 2, "a": 3, "cat": 4, "dog": 5}
for cell in ["rnn", "lstm"]:
    torch.manual_seed(0)
    model = CaptioningRNN(word_to_idx, input_dim=16, wordvec_dim=8,
                          hidden_dim=12, cell_type=cell, dtype=torch.float32)
    feats = torch.randn(4, 16)
    caps = torch.randint(3, 6, size=(4, 6))
    loss = model.loss(feats, caps)
    check(f"CaptioningRNN/{cell} loss 是有限数",
          np.isfinite(loss.item()) and loss.item() > 0, f"loss={loss.item():.4f}")

    sampled = model.sample(feats, max_length=7)
    check(f"CaptioningRNN/{cell} sample 形状", tuple(sampled.shape) == (4, 7))
    check(f"CaptioningRNN/{cell} sample 取值合法",
          int(sampled.min()) >= 0 and int(sampled.max()) < len(word_to_idx))

print("=" * 60)
print("6) A2 优化器")
wv = np.array([1.0, 2.0]); gw = np.array([0.1, 0.2])
w1, cfg = sgd_momentum(wv.copy(), gw, {"learning_rate": 0.1, "momentum": 0.9})
check("momentum", np.allclose(w1, [0.99, 1.98]))
w1, cfg = rmsprop(wv.copy(), gw, {"learning_rate": 0.1})
check("rmsprop", np.allclose(w1, wv - 0.1 * gw / (np.sqrt(0.01 * gw ** 2) + 1e-8), atol=1e-6))
w1, cfg = adam(wv.copy(), gw, {"learning_rate": 0.1})
check("adam", np.allclose(w1, wv - 0.1 * np.sign(gw), atol=1e-3))

print("=" * 60)
print("全部通过" if ok_all else "有失败项")
sys.exit(0 if ok_all else 1)
