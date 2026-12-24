import os, time, struct
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
OUT = "/tmp/teacher_train"; dev = torch.device("cuda:0")
uc = np.load(OUT + "/uc.npz", allow_pickle=True); tg = np.load(OUT + "/targets.npz", allow_pickle=True)
U = np.asarray(uc["u"], dtype=np.float32); C = np.asarray(tg["codes"], dtype=np.int32)
U8 = np.stack([np.fromfile(f"/tmp/jev_u/u_{i}.bin", dtype=np.float32).reshape(128,2048) for i in range(8)])
C8 = np.stack([np.fromfile(f"/tmp/jev_u/gen_{i}.codes", dtype=np.int32) for i in range(8)])
U = np.concatenate([U, U8], 0); C = np.concatenate([C, C8], 0); N = U.shape[0]
T = np.zeros((N, 1024, 18), dtype=np.float32)
for b in range(18): T[:, :, b] = ((C >> b) & 1).astype(np.float32)
grid = (16, 8); hid = 512
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2048, hid), nn.GELU(approximate="tanh"), nn.Linear(hid, hid), nn.GELU(approximate="tanh"), nn.Linear(hid, 18))
    def forward(self, u):
        u = (u - u.mean(dim=-1, keepdim=True)) / (u.std(dim=-1, unbiased=False, keepdim=True) + 1e-5)
        b = u.shape[0]; x = u.reshape(b, grid[0], grid[1], 2048).permute(0,3,1,2)
        x = F.interpolate(x, size=(32,32), mode="bilinear", align_corners=False)
        return self.net(x.permute(0,2,3,1).reshape(b, 1024, 2048))
torch.manual_seed(0); m = Head().to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
steps = 4000; bs = 16; sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
Uall = torch.from_numpy(U).to(dev); Tall = torch.from_numpy(T).to(dev)
t0 = time.time()
for step in range(steps):
    idx = torch.randint(0, N, (bs,))
    xu = Uall[idx].clone(); xt = Tall[idx].clone()
    fh = torch.rand(bs) < 0.5; fv = torch.rand(bs) < 0.5
    for i in range(bs):
        if fh[i]: xu[i] = xu[i].reshape(grid[0], grid[1], 2048).flip(1).reshape(128, 2048); xt[i] = xt[i].reshape(32,32,18).flip(1).reshape(1024,18)
        if fv[i]: xu[i] = xu[i].reshape(grid[0], grid[1], 2048).flip(0).reshape(128, 2048); xt[i] = xt[i].reshape(32,32,18).flip(0).reshape(1024,18)
    opt.zero_grad(); loss = F.binary_cross_entropy_with_logits(m(xu), xt); loss.backward(); opt.step(); sched.step()
    if step % 500 == 0 or step == steps - 1:
        accs = 0.0; n = 0
        with torch.no_grad():
            for s0 in range(0, N, 16):
                uu = Uall[s0:s0+16]; tt = Tall[s0:s0+16]
                accs += ((m(uu) > 0).float() == tt).float().sum().item(); n += tt.numel()
        print("step", step, "loss", round(float(loss),4), "fit_bitacc", round(accs/n,4), "%.1fs" % (time.time()-t0), flush=True)
parts = [struct.pack("<8s6i", b"OMV2HD1", 1, 2048, hid, 18, grid[0], grid[1])]
for layer in m.net:
    if isinstance(layer, nn.Linear):
        parts.append(layer.weight.detach().float().cpu().numpy().astype(np.float32).tobytes())
        parts.append(layer.bias.detach().float().cpu().numpy().astype(np.float32).tobytes())
path = OUT + "/jeveration-openmagvit2-head.bin"
open(path, "wb").write(b"".join(parts))
print("wrote", path, os.path.getsize(path), flush=True)
