"""Assignment 3 核心正确性测试"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'a3', 'assignment3'))

import math
import numpy as np
import torch
import torch.nn as nn

from cs231n.transformer_layers import (
    PositionalEncoding, MultiHeadAttention, TransformerDecoderLayer,
    TransformerEncoderLayer, PatchEmbedding,
)
from cs231n.classifiers.transformer import CaptioningTransformer, VisionTransformer
from cs231n.gaussian_diffusion import GaussianDiffusion, extract
from cs231n.unet import Unet
from cs231n.simclr.contrastive_loss import (
    sim, simclr_loss_naive, simclr_loss_vectorized,
    sim_positive_pairs, compute_sim_matrix,
)

torch.manual_seed(231)
ok_all = True

def check(name, cond, info=""):
    global ok_all
    print(("  [OK]   " if cond else "  [FAIL] ") + name + ("  " + info if info else ""))
    if not cond:
        ok_all = False

print("=" * 60)
print("1) 位置编码")
pe_layer = PositionalEncoding(embed_dim=8, dropout=0.0, max_len=10)
pe = pe_layer.pe[0]                       # (max_len, embed_dim)
check("pe 形状", tuple(pe.shape) == (10, 8))
check("位置0 的 sin 列全为 0", np.allclose(pe[0, 0::2].numpy(), 0))
check("位置0 的 cos 列全为 1", np.allclose(pe[0, 1::2].numpy(), 1))
# 手算位置1第0列：sin(1 * 1) = sin(1)
check("位置1 第0列 = sin(1)", abs(pe[1, 0].item() - math.sin(1.0)) < 1e-6,
      f"{pe[1,0].item():.6f} vs {math.sin(1.0):.6f}")
# 手算位置1第2列：频率 = 10000^(-2/8)
freq2 = 10000.0 ** (-2.0 / 8)
check("位置1 第2列 = sin(10000^(-2/8))", abs(pe[1, 2].item() - math.sin(freq2)) < 1e-6)

x = torch.randn(2, 5, 8)
out = pe_layer(x)
check("forward 形状", tuple(out.shape) == (2, 5, 8))
check("forward = 输入 + 编码", torch.allclose(out, x + pe[:5].unsqueeze(0), atol=1e-6))

print("=" * 60)
print("2) 多头注意力")
attn = MultiHeadAttention(embed_dim=8, num_heads=2, dropout=0.0)
q = torch.randn(3, 4, 8)
out = attn(q, q, q)
check("自注意力形状", tuple(out.shape) == (3, 4, 8))

# mask 测试：把所有位置都屏蔽掉，输出应该是 0（softmax 全 -inf 会变 nan，
# 所以改测"屏蔽部分位置"：屏蔽掉第 1 个 key，看权重是否为 0）
mask = torch.ones(4, 4)
mask[:, 1] = 0                            # 谁都不许看第 1 个位置
out_masked = attn(q, q, q, attn_mask=mask)
check("带 mask 形状", tuple(out_masked.shape) == (3, 4, 8))
check("mask 后输出不等于无 mask", not torch.allclose(out, out_masked, atol=1e-4))

# 因果 mask 下，第 0 个位置的输出不应受后面位置影响
causal = torch.tril(torch.ones(4, 4))
q2 = torch.randn(1, 4, 8)
out_a = attn(q2, q2, q2, attn_mask=causal)
q2_mod = q2.clone()
q2_mod[:, 3, :] += 100.0                  # 大幅改动最后一个位置
out_b = attn(q2_mod, q2_mod, q2_mod, attn_mask=causal)
check("因果掩码：改动未来不影响过去",
      torch.allclose(out_a[:, 0, :], out_b[:, 0, :], atol=1e-5),
      f"diff={torch.max(torch.abs(out_a[:,0,:]-out_b[:,0,:])).item():.2e}")

print("=" * 60)
print("3) 编码器 / 解码器层")
enc = TransformerEncoderLayer(input_dim=8, num_heads=2, dim_feedforward=16, dropout=0.0)
src = torch.randn(2, 5, 8)
check("encoder 层形状", tuple(enc(src).shape) == (2, 5, 8))

dec = TransformerDecoderLayer(input_dim=8, num_heads=2, dim_feedforward=16, dropout=0.0)
tgt = torch.randn(2, 4, 8)
mem = torch.randn(2, 5, 8)
check("decoder 层形状", tuple(dec(tgt, mem).shape) == (2, 4, 8))

print("=" * 60)
print("4) PatchEmbedding 切块正确性")
pe_mod = PatchEmbedding(img_size=8, patch_size=4, in_channels=3, embed_dim=16)
img = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).reshape(2, 3, 8, 8)
emb = pe_mod(img)
check("patch embedding 形状", tuple(emb.shape) == (2, 4, 16), str(emb.shape))
# 手算：第一个 patch 应该是 img[0, :, 0:4, 0:4] 拍平，再过 proj
manual_patch = img[0, :, 0:4, 0:4].reshape(-1)
expected = pe_mod.proj(manual_patch.unsqueeze(0))[0]
check("第1个 patch 内容正确", torch.allclose(emb[0, 0], expected, atol=1e-5))
# 第 2 个 patch 应该是 img[0, :, 0:4, 4:8]
manual_patch2 = img[0, :, 0:4, 4:8].reshape(-1)
expected2 = pe_mod.proj(manual_patch2.unsqueeze(0))[0]
check("第2个 patch 内容正确", torch.allclose(emb[0, 1], expected2, atol=1e-5))

print("=" * 60)
print("5) CaptioningTransformer / VisionTransformer 可用性")
word_to_idx = {"<NULL>": 0, "<START>": 1, "<END>": 2, "a": 3, "cat": 4, "dog": 5}
model = CaptioningTransformer(word_to_idx, input_dim=16, wordvec_dim=32,
                              num_heads=4, num_layers=2, max_length=20)
model.eval()
feats = torch.randn(3, 16)
caps = torch.randint(3, 6, size=(3, 6))
with torch.no_grad():
    scores = model(feats, caps)
check("CaptioningTransformer 输出形状", tuple(scores.shape) == (3, 6, 6), str(scores.shape))
check("scores 是有限数", torch.isfinite(scores).all().item())

with torch.no_grad():
    sampled = model.sample(feats, max_length=7)
check("sample 形状", tuple(sampled.shape) == (3, 7))
check("sample 取值合法", sampled.min() >= 0 and sampled.max() < 6)

vit = VisionTransformer(img_size=16, patch_size=8, in_channels=3, embed_dim=32,
                        num_layers=2, num_heads=4, dim_feedforward=64, num_classes=10)
vit.eval()
with torch.no_grad():
    logits = vit(torch.randn(4, 3, 16, 16))
check("VisionTransformer 输出形状", tuple(logits.shape) == (4, 10), str(logits.shape))

print("=" * 60)
print("6) 扩散模型数学公式")
class DummyModel(nn.Module):
    """假装是一个噪声预测网络：直接返回输入，方便验证公式"""
    def forward(self, x, t, **kw):
        return x

diff = GaussianDiffusion(DummyModel(), image_size=8, timesteps=100,
                         objective="pred_noise", beta_schedule="linear")

# q_sample 手算验证：x_t = sqrt(ab)*x0 + sqrt(1-ab)*noise
x0 = torch.randn(2, 3, 8, 8)
noise = torch.randn_like(x0)
t = torch.tensor([0, 50])
ab = diff.alphas_cumprod[t].view(-1, 1, 1, 1)
expected_xt = torch.sqrt(ab) * x0 + torch.sqrt(1 - ab) * noise
xt = diff.q_sample(x0, t, noise)
check("q_sample 公式正确", torch.allclose(xt, expected_xt, atol=1e-5),
      f"diff={torch.max(torch.abs(xt-expected_xt)).item():.2e}")

# 两个方向互逆
x0_rec = diff.predict_start_from_noise(xt, t, noise)
check("predict_start_from_noise 能还原 x0", torch.allclose(x0_rec, x0, atol=1e-4),
      f"diff={torch.max(torch.abs(x0_rec-x0)).item():.2e}")

noise_rec = diff.predict_noise_from_start(xt, t, x0)
check("predict_noise_from_start 能还原 noise", torch.allclose(noise_rec, noise, atol=1e-4),
      f"diff={torch.max(torch.abs(noise_rec-noise)).item():.2e}")

# 训练损失应该是一个有限正数
class ZeroModel(nn.Module):
    def forward(self, x, t, **kw):
        return torch.zeros_like(x)

diff0 = GaussianDiffusion(ZeroModel(), image_size=8, timesteps=100)
loss = diff0.p_losses(torch.rand(4, 3, 8, 8))
check("p_losses 是有限标量", torch.isfinite(loss).item() and loss.item() > 0,
      f"loss={loss.item():.4f}")

# p_sample 形状
out = diff0.p_sample(torch.randn(2, 3, 8, 8), 50)
check("p_sample 形状", tuple(out.shape) == (2, 3, 8, 8))

print("=" * 60)
print("7) U-Net 形状")
unet = Unet(dim=16, condition_dim=32, dim_mults=(1, 2), channels=3)
unet.eval()
xx = torch.randn(2, 3, 16, 16)
tt = torch.tensor([1, 2])
with torch.no_grad():
    yy = unet(xx, tt, {"text_emb": torch.randn(2, 32)})
check("U-Net 输出形状", tuple(yy.shape) == (2, 3, 16, 16), str(yy.shape))

with torch.no_grad():
    yy2 = unet(xx, tt, {"text_emb": torch.randn(2, 32), "cfg_scale": 2.0})
check("U-Net CFG 输出形状", tuple(yy2.shape) == (2, 3, 16, 16))
check("CFG 改变了输出", not torch.allclose(yy, yy2))

print("=" * 60)
print("8) SimCLR 对比损失")
a = torch.randn(4, 8)
b = torch.randn(4, 8)
check("sim 是标量且在 [-1,1]", sim(a[0], b[0]).dim() == 0 and abs(sim(a[0], b[0]).item()) <= 1.0 + 1e-5)

tau = 0.5
loss_naive = simclr_loss_naive(a, b, tau)
loss_vec = simclr_loss_vectorized(a, b, tau, device="cpu")
check("naive 与 vectorized 一致",
      abs(loss_naive.item() - loss_vec.item()) < 1e-5,
      f"{loss_naive.item():.6f} vs {loss_vec.item():.6f}")

check("sim_positive_pairs 形状", tuple(sim_positive_pairs(a, b).shape) == (4, 1))
check("sim_matrix 形状", tuple(compute_sim_matrix(torch.cat([a, b], 0)).shape) == (8, 8))
check("sim_matrix 对角线为 1",
      torch.allclose(torch.diagonal(compute_sim_matrix(torch.cat([a, b], 0))),
                     torch.ones(8), atol=1e-5))

# 完美对齐时损失应该很小，随机时接近 log(2N-1)
perfect = simclr_loss_vectorized(a, a.clone(), tau, device="cpu")
random_like = simclr_loss_vectorized(a, torch.randn(4, 8), tau, device="cpu")
check("完美对齐的损失 < 随机配对的损失",
      perfect.item() < random_like.item(),
      f"{perfect.item():.4f} < {random_like.item():.4f}")

print("=" * 60)
print("全部通过" if ok_all else "有失败项")
sys.exit(0 if ok_all else 1)
