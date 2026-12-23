import json, os, sys
import torch
import torch.nn.functional as F
from safetensors import safe_open
D = os.path.expanduser("~/.cache/tlaloc-checkpoints/nemochonk")
idx = json.load(open(os.path.join(D, "consolidated.safetensors.index.json")))["weight_map"]
H={}
def raw(name):
    sh=idx[name]
    if sh not in H: H[sh]=safe_open(os.path.join(D,sh),framework="pt")
    return H[sh].get_tensor(name)
def load(name): return raw(name).float()
E2M1=torch.tensor([0,.5,1,1.5,2,3,4,6,-0,-.5,-1,-1.5,-2,-3,-4,-6])
def mxfp4_dequant(wname):
    packed=raw(wname).view(torch.uint8)  # [rows, cols/2]
    sc=raw(wname.replace(".weight",".weight_scale")).view(torch.uint8)  # [rows, cols/32]
    rows, half = packed.shape; cols=half*2
    lo=(packed & 0xF).long(); hi=(packed>>4).long()
    vals=torch.stack([E2M1[lo],E2M1[hi]],dim=-1).reshape(rows,cols)  # even low
    scale=torch.pow(2.0, sc.float()-127).repeat_interleave(32,dim=1)
    return vals*scale
params=json.load(open(os.path.join(D,"params.json")))
moe=params["moe"]; clamp=params["squared_relu_tanh_clamp_scale"]; eps=params["norm_eps"]
latent=moe["expert_latent_dim"]; topk=moe["num_experts_per_tok"]; E=moe["num_experts"]
def sqrelu(x): return torch.relu(clamp*torch.tanh(x/clamp))**2
def rmsnorm(x,w): return x*torch.rsqrt((x*x).mean(-1,keepdim=True)+eps)*w
P="layers.7."  # GDP+MoE layer
torch.manual_seed(1)
T=4; dim=3072
xin=torch.randn(T,dim)  # routed input (normed shortcut read)
xs=torch.randn(T,dim)   # shared input (post-mixer)
logits=xin@load(P+"gate.weight").t()
bias=load(P+"router_biases")
sel=torch.topk(logits+bias,topk,dim=-1).indices
w=torch.sigmoid(logits.gather(1,sel)); w=w/w.sum(-1,keepdim=True)*moe["routed_scale"]
z=rmsnorm(xin@load(P+"routed_expert_down_proj.weight").t(), load(P+"routed_expert_norm.weight"))
routed=torch.zeros(T,latent)
for t in range(T):
    for j in range(topk):
        e=sel[t,j].item()
        w1=mxfp4_dequant(f"{P}experts.{e}.w1.weight")  # [I, latent]
        w2=mxfp4_dequant(f"{P}experts.{e}.w2.weight")  # [latent, I]
        h=sqrelu(z[t]@w1.t())
        routed[t]+=w[t,j]*(h@w2.t())
routed=routed@load(P+"routed_expert_up_proj.weight").t()
shared=sqrelu(xs@load(P+"shared_experts.w1.weight").t())@load(P+"shared_experts.w2.weight").t()
out=routed+shared
print("MoE ref out stats: mean",float(out.mean()),"std",float(out.std()),"min",float(out.min()),"max",float(out.max()))
print("routed std",float(routed.std()),"shared std",float(shared.std()))
print("out first8:",[round(x,5) for x in out.flatten()[:8].tolist()])
out.numpy().tofile("/tmp/moe_ref_out.f32")
json.dump({"xin":xin.numpy().tolist(),"xs":xs.numpy().tolist()},open("/tmp/moe_ref_in.json","w"))
sys.stdout.flush(); os._exit(0)
