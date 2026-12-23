import json, os
import torch
import torch.nn.functional as F
from safetensors import safe_open

D = os.path.expanduser("~/.cache/tlaloc-checkpoints/nemochonk")
idx = json.load(open(os.path.join(D, "consolidated.safetensors.index.json")))["weight_map"]
handles = {}
def load(name):
    sh = idx[name]
    if sh not in handles:
        handles[sh] = safe_open(os.path.join(D, sh), framework="pt")
    return handles[sh].get_tensor(name).float()

P = "layers.0.attention."
wq = load(P+"wq.weight"); wk = load(P+"wk.weight"); wv = load(P+"wv.weight")
wo = load(P+"wo.weight"); wo_gate = load(P+"wo_gate.weight")
w_beta = load(P+"w_beta.weight"); w_decay = load(P+"w_decay.weight")
A_log = load(P+"decay.A_log"); dt_bias = load(P+"decay.dt_bias")
o_norm = load(P+"o_norm.weight")
cq = load(P+"q_conv1d.weight"); ck = load(P+"k_conv1d.weight"); cv = load(P+"v_conv1d.weight")

T = 4; Dm = 3072; hk = hv = 24; dk = 128; dv = 64; nhh = 3; K = 4
torch.manual_seed(0)
hn = torch.randn(T, Dm)
hn.numpy().tofile("/tmp/gdp_ref_in.f32")

def conv_silu(x, w):
    C = x.shape[1]
    xp = F.pad(x, (0, 0, K-1, 0))
    y = torch.zeros(T, C)
    for j in range(K):
        y += xp[j:j+T] * w[:, j].unsqueeze(0)
    return F.silu(y)

def l2norm(x):
    return x * torch.rsqrt((x*x).sum(-1, keepdim=True) + 1e-6)

q = conv_silu(hn @ wq.t(), cq).view(T, hk, dk)
q = l2norm(q) * (dk ** -0.5)
k = conv_silu(hn @ wk.t(), ck).view(T, nhh, hk, dk)
k = l2norm(k)
v = conv_silu(hn @ wv.t(), cv).view(T, nhh, hv, dv)
beta = torch.sigmoid(hn @ w_beta.t()).view(T, nhh, hv)
a = hn @ w_decay.t()
g = -torch.exp(A_log) * F.softplus(a + dt_bias)
alpha = torch.exp(g)

S = torch.zeros(hv, dk, dv)
out = torch.zeros(T, hv, dv)
for t in range(T):
    S = S * alpha[t].view(hv, 1, 1)
    for j in range(nhh):
        kq = k[t, j]
        u = torch.einsum("hkv,hk->hv", S, kq)
        cf = beta[t, j].view(hv, 1) * (v[t, j] - u)
        S = S + torch.einsum("hk,hv->hkv", kq, cf)
    out[t] = torch.einsum("hkv,hk->hv", S, q[t])

gate = F.silu(hn @ wo_gate.t()).view(T, hv, dv)
gated = out * gate
gn = o_norm.view(hv, dv)
var = (gated*gated).mean(-1, keepdim=True)
normed = gated * torch.rsqrt(var + 1e-5) * gn
result = normed.reshape(T, hv*dv) @ wo.t()
result.numpy().tofile("/tmp/gdp_ref_out.f32")
print("ref out stats: mean", result.mean().item(), "std", result.std().item(), "min", result.min().item(), "max", result.max().item())
print("ref first8:", result.flatten()[:8].tolist())
import sys; sys.stdout.flush(); os._exit(0)
