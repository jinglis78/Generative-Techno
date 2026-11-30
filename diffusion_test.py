import pickle, math, copy, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

import numpy as np
import torchaudio.functional as taF
from scipy.io.wavfile import write

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

with open("./DPTE/specgrams.pkl", "rb") as f:          # adjust to your pickle's path
    spec = torch.as_tensor(pickle.load(f)).float()      # (N, 513, 296), dB

x = ((spec + 100.0) / 100.0)[:, :512, :]                # same normalisation as before, top bin dropped
mean, std = x.mean(), x.std()
x = ((x - mean) / std).unsqueeze(1)                     # (N, 1, 512, 296), roughly zero mean, unit variance
loader = DataLoader(TensorDataset(x), batch_size=8, shuffle=True, drop_last=True)

def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)

def specgram_to_wav(normed, path, mag=1, SAMPLERATE = 22500, WINDOW = 1024, HOP = 261):
    """Invert a normalised spectrogram to audio with Griffin-Lim and write a 16-bit wav.

    normed: (T, 513) tensor, values in [0, 1] (frames first).
    mag:    extra gain on the output waveform (used to make small residuals audible).
    """
    spec = normed.detach().cpu().float().T            # (513, T): torchaudio wants bins first
    db = spec * 100.0 - 100.0                         # undo (dB + 100) / 100
    magnitude = 10.0 ** (db / 20.0)                   # undo 20 * log10(magnitude)
    waveform = taF.griffinlim(
        magnitude,
        window=torch.hann_window(WINDOW),
        n_fft=WINDOW,
        hop_length=HOP,
        win_length=WINDOW,
        power=1.0,                                    # input is a magnitude, not power
        n_iter=200,
        momentum=0.99,
        length=None,
        rand_init=True,
    )
    waveform = (waveform * 2.0 * mag).numpy()         # x2 gain, plus optional extra gain
    write(path, SAMPLERATE, (np.clip(waveform, -1, 1) * 32767).astype(np.int16))

class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, t_dim):
        super().__init__()
        self.n1 = nn.GroupNorm(8, c_in)
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.t = nn.Linear(t_dim, c_out)
        self.n2 = nn.GroupNorm(8, c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(F.silu(temb))[:, :, None, None]       # tell the block the noise level
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)

class AttnBlock(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.n = nn.GroupNorm(8, c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.n(x).flatten(2).transpose(1, 2)             # (B, H*W, C)
        h, _ = self.attn(h, h, h, need_weights=False)
        return x + h.transpose(1, 2).reshape(B, C, H, W)

class UNet(nn.Module):
    def __init__(self, base=32, mults=(1, 2, 4, 8), t_dim=128):
        super().__init__()
        chs = [base * m for m in mults]                       # 32, 64, 128, 256
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.inp = nn.Conv2d(3, chs[0], 3, padding=1)         # image + 2 coordinate channels
        self.enc = nn.ModuleList([ResBlock(chs[0], chs[0], t_dim)] +
                                 [ResBlock(chs[i - 1], chs[i], t_dim) for i in range(1, len(chs))])
        self.down = nn.ModuleList([nn.Conv2d(chs[i], chs[i], 3, stride=2, padding=1)
                                   for i in range(len(chs) - 1)])
        self.mid1 = ResBlock(chs[-1], chs[-1], t_dim)
        self.attn = AttnBlock(chs[-1])
        self.mid2 = ResBlock(chs[-1], chs[-1], t_dim)
        self.dec = nn.ModuleList([ResBlock(chs[i + 1] + chs[i], chs[i], t_dim)
                                  for i in reversed(range(len(chs) - 1))])
        self.out = nn.Sequential(nn.GroupNorm(8, chs[0]), nn.SiLU(), nn.Conv2d(chs[0], 1, 3, padding=1))

    def forward(self, x, t):
        B, _, H, W = x.shape
        yy = torch.linspace(-1, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
        xx = torch.linspace(-1, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
        h = self.inp(torch.cat([x, yy, xx], dim=1))
        temb = self.t_mlp(timestep_embedding(t, self.t_dim))

        skips = []
        for i, blk in enumerate(self.enc):
            if i > 0:
                h = self.down[i - 1](h)
            h = blk(h, temb)
            skips.append(h)
        skips.pop()                                           # coarsest level feeds the middle directly
        h = self.mid2(self.attn(self.mid1(h, temb)), temb)
        for blk in self.dec:
            s = skips.pop()
            h = F.interpolate(h, size=s.shape[-2:], mode="nearest")   # upsample + conv avoids checkerboards
            h = blk(torch.cat([h, s], dim=1), temb)
        return self.out(h)

# quick shape check before training
net = UNet().to(device)
print(net(torch.randn(2, 1, 512, 296, device=device), torch.tensor([10, 500], device=device)).shape)  # (2, 1, 512, 296)
print(sum(p.numel() for p in net.parameters()) / 1e6, "M parameters")

class Diffusion:
    def __init__(self, T=1000, device="cpu"):
        self.T = T
        betas = torch.linspace(1e-4, 0.02, T, device=device)          # linear noise schedule
        self.alphas_cumprod = torch.cumprod(1 - betas, dim=0)

    def q_sample(self, x0, t, noise):                                  # jump straight to noise level t
        ab = self.alphas_cumprod[t].view(-1, 1, 1, 1)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

diff = Diffusion(1000, device)
model = UNet().to(device)
ema = copy.deepcopy(model).eval()                                      # smoothed copy gives cleaner samples
for p in ema.parameters():
    p.requires_grad_(False)

opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.0)
epochs = 2

for epoch in range(1, epochs + 1):
    total, n = 0.0, 0
    for (x0,) in loader:
        x0 = x0.to(device)
        t = torch.randint(0, diff.T, (x0.size(0),), device=device)
        noise = torch.randn_like(x0)
        loss = F.mse_loss(model(diff.q_sample(x0, t, noise), t), noise)  # predict the added noise
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(0.999).add_(pm, alpha=0.001)
        total += loss.item() * x0.size(0); n += x0.size(0)
    print(f"epoch {epoch}  loss {total / n:.4f}")
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "mean": mean, "std": std}, "diffusion.pth")

@torch.no_grad()

def ddim_sample(net, diff, shape, steps=100):
    x = torch.randn(shape, device=device)
    ts = torch.linspace(diff.T - 1, 0, steps, device=device).long()
    for i, t in enumerate(ts):
        ab = diff.alphas_cumprod[t]
        ab_prev = diff.alphas_cumprod[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=device)
        eps = net(x, t.expand(shape[0]))
        x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
        x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
    return x

samples = ddim_sample(ema, diff, (2, 1, 512, 296))
gen = samples.cpu() * std + mean                                # back to (db + 100) / 100 units
spec = torch.cat([gen[0, 0], gen[0, 0, -1:]], dim=0)             # restore 513 bins by repeating the top row
specgram_to_wav(spec.T, "diffusion_sample.wav")                  # (296, 513) frames-first