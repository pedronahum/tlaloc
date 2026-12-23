import json, os, sys
import torch
import torch.nn.functional as F
from safetensors import safe_open
D = os.path.expanduser("~/.cache/tlaloc-checkpoints/nemochonk")
idx = json.load(open(os.path.join(D, "consolidated.safetensors.index.json")))["weight_map"]
H={}
def load(name):
    sh=idx[name]
    if sh not in H: H[sh]=safe_open(os.path.join(D,sh),framework="pt")
    return H[sh].get_tensor(name).float()
params=json.load(open(os.path.join(D,"params.json")))
dsa=params["dsa"]; eps=dsa["norm_eps"]; topk=dsa["topk"]
ih=dsa["n_heads"]; idim=dsa["head_dim"]  # indexer heads/dim
P="layers.5.attention."
dim=3072; nh=16; nkv=1; hd=256
def layernorm(x,w,b,e):
    xm=x-x.mean(-1,keepdim=True)
    return xm*torch.rsqrt((xm*xm).mean(-1,keepdim=True)+e)*w+b
T=8
torch.manual_seed(2)
xn=torch.randn(T,dim)
xn.numpy().tofile("/tmp/dsa_ref_in.f32")
q=(xn@load(P+"wq.weight").t()).view(T,nh,hd)
k=(xn@load(P+"wk.weight").t()).view(T,nkv,hd)
v=(xn@load(P+"wv.weight").t()).view(T,nkv,hd)
xLn=layernorm(xn, load(P+"indexer.q_input_norm.weight"), load(P+"indexer.q_input_norm.bias"), eps)
qIdx=(xLn@load(P+"indexer.wq_b.weight").t()).view(T,ih,idim)
kIdx=layernorm(xn@load(P+"indexer.wk.weight").t(), load(P+"indexer.k_norm.weight"), load(P+"indexer.k_norm.bias"), eps)
weights=xn@load(P+"indexer.weights_proj.weight").t()  # [T, ih]
scale=(idim**-0.5)*(ih**-0.5)
# indexer scores [T,T]: sum_h weights[t,h]*relu(qIdx[t,h].kIdx[s])
scores=torch.zeros(T,T)
for t in range(T):
    for s in range(T):
        dot=(qIdx[t]*kIdx[s].unsqueeze(0)).sum(-1)  # [ih]
        scores[t,s]=scale*(weights[t]*torch.relu(dot)).sum()
# causal + top-k (ctx T <= topk -> keep all causal)
att=torch.zeros(T,nh,hd)
for t in range(T):
    sel=[s for s in range(t+1)]  # causal, all (T<=topk)
    ks=k[sel,0]; vs=v[sel,0]  # [n, hd]
    logits=(q[t]@ks.t())*(hd**-0.5)  # [nh, n]
    p=torch.softmax(logits,dim=-1)
    att[t]=p@vs  # [nh, hd]
out=att.reshape(T,nh*hd)@load(P+"wo.weight").t()
out.numpy().tofile("/tmp/dsa_ref_out.f32")
print("DSA ref out stats: mean",float(out.mean()),"std",float(out.std()),"min",float(out.min()),"max",float(out.max()))
print("DSA ref first8:",[round(x,5) for x in out.flatten()[:8].tolist()])
sys.stdout.flush(); os._exit(0)
