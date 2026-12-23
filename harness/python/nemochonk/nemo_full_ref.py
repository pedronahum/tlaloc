import json, os, sys
import torch
import torch.nn.functional as F
from safetensors import safe_open

D = os.path.expanduser("~/.cache/tlaloc-checkpoints/nemochonk")
idx = json.load(open(os.path.join(D, "consolidated.safetensors.index.json")))["weight_map"]
H = {}
def load(name):
    sh = idx[name]
    if sh not in H: H[sh] = safe_open(os.path.join(D, sh), framework="pt")
    return H[sh].get_tensor(name).float()

params = json.load(open(os.path.join(D, "params.json")))
dim = params["dim"]; vocab = params["vocab_size"]; eps = params["norm_eps"]
gdp = params["gdp"]; dsa = params["dsa"]; moe = params["moe"]
hk = gdp["n_qk_heads"]; hv = gdp["n_v_heads"]; dk = gdp["qk_head_dim"]; dv = gdp["v_head_dim"]
nhh = gdp["num_householder"]; K = gdp["conv_kernel_size"]
nstreams = params["residual"]["wide_residual"]["num_residuals"]
max_forget = params["residual"]["wide_residual"]["retention"]["max_forget"]
clamp = params["squared_relu_tanh_clamp_scale"]

def rmsnorm(x, w, e=eps):
    return x * torch.rsqrt((x*x).mean(-1, keepdim=True) + e) * w
def layernorm(x, w, b, e):
    xm = x - x.mean(-1, keepdim=True)
    return xm * torch.rsqrt((xm*xm).mean(-1, keepdim=True) + e) * w + b
def l2norm(x): return x * torch.rsqrt((x*x).sum(-1, keepdim=True) + 1e-6)
def conv_silu(x, w):
    T, C = x.shape; Kk = w.shape[1]
    xp = F.pad(x, (0,0,Kk-1,0)); y = torch.zeros(T, C)
    for j in range(Kk): y += xp[j:j+T] * w[:, j].unsqueeze(0)
    return F.silu(y)
def sqrelu(x): return torch.relu(clamp * torch.tanh(x / clamp))**2

def read(streams, logit):
    r = streams.view(-1, nstreams, dim)
    return (torch.sigmoid(logit).view(1, nstreams, 1) * r).sum(1)
def write(streams, update, wl, rl):
    r = streams.view(-1, nstreams, dim)
    ret = (1 - max_forget * torch.sigmoid(-rl)).view(1, nstreams, 1)
    wr = (2 * torch.sigmoid(wl)).view(1, nstreams, 1)
    return (r * ret + update.unsqueeze(1) * wr).reshape(-1, nstreams*dim)

def gdp_mixer(hn, P):
    T = hn.shape[0]
    q = l2norm(conv_silu(hn @ load(P+"wq.weight").t(), load(P+"q_conv1d.weight")).view(T, hk, dk)) * dk**-0.5
    k = l2norm(conv_silu(hn @ load(P+"wk.weight").t(), load(P+"k_conv1d.weight")).view(T, nhh, hk, dk))
    v = conv_silu(hn @ load(P+"wv.weight").t(), load(P+"v_conv1d.weight")).view(T, nhh, hv, dv)
    beta = torch.sigmoid(hn @ load(P+"w_beta.weight").t()).view(T, nhh, hv)
    a = hn @ load(P+"w_decay.weight").t()
    alpha = torch.exp(-torch.exp(load(P+"decay.A_log")) * F.softplus(a + load(P+"decay.dt_bias")))
    S = torch.zeros(hv, dk, dv); out = torch.zeros(T, hv, dv)
    for t in range(T):
        S = S * alpha[t].view(hv,1,1)
        for j in range(nhh):
            kq = k[t,j]; u = torch.einsum("hkv,hk->hv", S, kq)
            S = S + torch.einsum("hk,hv->hkv", kq, beta[t,j].view(hv,1)*(v[t,j]-u))
        out[t] = torch.einsum("hkv,hk->hv", S, q[t])
    gate = F.silu(hn @ load(P+"wo_gate.weight").t()).view(T, hv, dv)
    gated = out * gate
    normed = gated * torch.rsqrt((gated*gated).mean(-1,keepdim=True)+eps) * load(P+"o_norm.weight").view(hv,dv)
    return normed.reshape(T, hv*dv) @ load(P+"wo.weight").t()

def dense_mlp(hn, P):
    return sqrelu(hn @ load(P+"w1.weight").t()) @ load(P+"w2.weight").t()

def moe_sublayer(xin, xs, P):
    # routed: router on xin (full hidden), latent experts
    logits = xin @ load(P+"gate.weight").t()  # [T, E]
    bias = load(P+"router_biases")
    E = moe["num_experts"]; topk = moe["num_experts_per_tok"]; latent = moe["expert_latent_dim"]
    sel = torch.topk(logits + bias, topk, dim=-1).indices  # [T, topk]
    w = torch.sigmoid(logits.gather(1, sel)); w = w / w.sum(-1, keepdim=True) * moe["routed_scale"]
    z = xin @ load(P+"routed_expert_down_proj.weight").t()  # [T, latent]
    z = rmsnorm(z, load(P+"routed_expert_norm.weight"))
    routed = torch.zeros(xin.shape[0], latent)
    for t in range(xin.shape[0]):
        for j in range(topk):
            e = sel[t,j].item()
            w1 = load(f"{P}experts.{e}.w1.weight")  # [I, latent] MXFP4-packed? need dequant
            w2 = load(f"{P}experts.{e}.w2.weight")
            h = sqrelu(z[t] @ w1.t())
            routed[t] += w[t,j] * (h @ w2.t())
    routed = routed @ load(P+"routed_expert_up_proj.weight").t()
    shared = sqrelu(xs @ load(P+"shared_experts.w1.weight").t()) @ load(P+"shared_experts.w2.weight").t()
    return routed + shared

# NOTE: experts are MXFP4-packed; this naive load treats them as f32 (WRONG) — skip MoE expert dequant here.
# We compute layers 0..4 (GDP+dense) only to isolate, then readout.
prompt = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 2599, 9056, 1398, 10188, 1460, 4]
T = len(prompt)
emb = load("tok_embeddings.weight")
h = emb[torch.tensor(prompt)]  # [T, dim]
streams = h.repeat(1, nstreams)
pattern = params["hybrid_layer_pattern"]
# decode physical layers
layers = []; i = 0
while i < len(pattern):
    c = pattern[i]
    if c == 'M' and i+1 < len(pattern) and pattern[i+1]=='E': layers.append(("GDP_MOE", i)); i += 2
    elif c == '*': layers.append(("DSA_MOE", i)); i += 2
    elif c == 'M': layers.append(("GDP", i)); i += 1
    elif c == '-': layers.append(("DENSE", i)); i += 1
    else: i += 1
NL = int(sys.argv[1]) if len(sys.argv) > 1 else 5
for li in range(NL):
    kind, ci = layers[li]; P = f"layers.{ci}."
    if kind in ("GDP", "GDP_MOE"):
        s0 = streams
        x = rmsnorm(read(s0, load(P+"attention_connection.reader.read_logit")), load(P+"attention_norm.weight"))
        mixed = gdp_mixer(x, P+"attention.")
        streams = write(s0, mixed, load(P+"attention_connection.writer.write_logit"), load(P+"attention_connection.writer.discount.retention_logit"))
    if kind == "DENSE":
        x = rmsnorm(read(streams, load(P+"ffn_connection.reader.read_logit")), load(P+"ffn_norm.weight"))
        out = dense_mlp(x, P+"ffn.ffn.")
        streams = write(streams, out, load(P+"ffn_connection.writer.write_logit"), load(P+"ffn_connection.writer.discount.retention_logit"))
    if kind in ("GDP_MOE", "DSA_MOE"):
        print(f"layer {li} {kind}: MoE/DSA skipped in this reference (MXFP4 dequant needed)", flush=True)
        break
hidden = rmsnorm(read(streams, load("wide_residual_readout.read_logit")), load("norm.weight"))
logits = hidden @ load("output.weight").t()
last = logits[-1]
top = torch.topk(last, 6)
print("REF last-token top6:", [(int(i), round(float(v),3)) for v,i in zip(top.values, top.indices)], flush=True)
print("REF argmax:", int(top.indices[0]), flush=True)
sys.stdout.flush(); os._exit(0)
