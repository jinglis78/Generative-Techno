
import pickle
import math
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, TensorDataset


# ============================================================
# Configuration
# ============================================================

DATA_PATH = "DPTE/specgrams.pkl"
CHECKPOINT_PATH = "spectrogram_diffusion.pth"

EPOCHS = 20
BATCH_SIZE = 8
LR = 2e-4

TIMESTEPS = 1000
BASE_CHANNELS = 16

SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Device:", device)


# ============================================================
# Load and normalise spectrograms
# ============================================================

with open(DATA_PATH, "rb") as f:
    spec = pickle.load(f)

spec = torch.as_tensor(np.asarray(spec), dtype=torch.float32)

print("Original shape:", tuple(spec.shape))
print("Original range:", spec.min().item(), spec.max().item())

# Expected shape: (N, 513, 296), values in dB [-100, 0].
assert spec.ndim == 3, "Expected spectrograms shaped (N, F, T)."
assert spec.shape[1:] == (513, 296), (
    "Expected (N, 513, 296). Check your spectrogram dimensions."
)

# Map dB [-100, 0] -> [-1, 1].
# Add a channel dimension for Conv2d: (N, 1, F, T).
x = ((spec.clamp(-100, 0) + 100.0) / 50.0) - 1.0
x = x.unsqueeze(1).contiguous()

print("Training tensor:", tuple(x.shape))
print("Normalised range:", x.min().item(), x.max().item())


# ============================================================
# Diffusion timestep embedding
# ============================================================

def timestep_embedding(t, dim):
    """Sinusoidal embedding of integer diffusion steps."""
    half = dim // 2

    freq = torch.exp(
        -math.log(10000)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / max(half - 1, 1)
    )

    angles = t.float().unsqueeze(1) * freq.unsqueeze(0)
    emb = torch.cat([angles.sin(), angles.cos()], dim=1)

    if dim % 2:
        emb = F.pad(emb, (0, 1))

    return emb


# ============================================================
# U-Net building blocks
# ============================================================

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()

        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)

        self.time_proj = nn.Linear(time_dim, out_ch)

        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

        self.skip = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Conv2d(in_ch, out_ch, 1)
        )

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))

        # Inject the diffusion timestep into every spatial location.
        h = h + self.time_proj(F.silu(t_emb))[:, :, None, None]

        h = self.conv2(F.silu(self.norm2(h)))

        return h + self.skip(x)


class SpectrogramUNet(nn.Module):
    """
    Predicts the noise in a noisy spectrogram.

    Input/output: (B, 1, 513, 296)
    """

    def __init__(self, base=32, time_dim=128):
        super().__init__()

        self.time_dim = time_dim

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 2),
            nn.SiLU(),
            nn.Linear(time_dim * 2, time_dim),
        )

        self.input_conv = nn.Conv2d(1, base, 3, padding=1)

        self.block0 = ResBlock(base, base, time_dim)
        self.down0 = nn.Conv2d(
            base, base * 2, kernel_size=4, stride=2, padding=1
        )

        self.block1 = ResBlock(base * 2, base * 2, time_dim)
        self.down1 = nn.Conv2d(
            base * 2, base * 4, kernel_size=4, stride=2, padding=1
        )

        self.block2 = ResBlock(base * 4, base * 4, time_dim)
        self.middle = ResBlock(base * 4, base * 4, time_dim)

        self.up1 = ResBlock(base * 4 + base * 2, base * 2, time_dim)
        self.up0 = ResBlock(base * 2 + base, base, time_dim)

        self.output_norm = nn.GroupNorm(8, base)
        self.output_conv = nn.Conv2d(base, 1, 3, padding=1)

    def forward(self, x, t):
        t_emb = timestep_embedding(t, self.time_dim)
        t_emb = self.time_mlp(t_emb)

        h0 = self.input_conv(x)
        h0 = self.block0(h0, t_emb)

        h1 = self.down0(h0)
        h1 = self.block1(h1, t_emb)

        h2 = self.down1(h1)
        h2 = self.block2(h2, t_emb)

        h = self.middle(h2, t_emb)

        h = F.interpolate(
            h, size=h1.shape[-2:], mode="nearest"
        )
        h = self.up1(torch.cat([h, h1], dim=1), t_emb)

        h = F.interpolate(
            h, size=h0.shape[-2:], mode="nearest"
        )
        h = self.up0(torch.cat([h, h0], dim=1), t_emb)

        return self.output_conv(F.silu(self.output_norm(h)))



class SimpleDiffusionCNN(nn.Module):
    def __init__(self, timesteps=1000, time_dim=32, channels=32):
        super().__init__()

        self.time_embedding = nn.Embedding(timesteps, time_dim)

        self.time_projection = nn.Sequential(
            nn.Linear(time_dim, channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
        )

        self.conv1 = nn.Conv2d(1, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv3 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv4 = nn.Conv2d(channels, 1, 3, padding=1)

        self.act = nn.SiLU()

    def forward(self, x, t):
        time = self.time_projection(self.time_embedding(t))
        time = time[:, :, None, None]

        h = self.act(self.conv1(x) + time)
        h = self.act(self.conv2(h))
        h = self.act(self.conv3(h))

        return self.conv4(h)
    
# ============================================================
# DDPM noise schedule
# ============================================================

# Linear beta schedule.
betas = torch.linspace(1e-4, 0.02, TIMESTEPS, device=device)
alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)


def extract(values, t, x_shape):
    """Gather one schedule value per batch item and broadcast it."""
    out = values.gather(0, t)
    return out.reshape(t.shape[0], *([1] * (len(x_shape) - 1)))


def add_noise(x0, t, noise):
    """
    Construct x_t directly from clean data x0 and random noise.
    """
    a = extract(alpha_bars, t, x0.shape)

    return a.sqrt() * x0 + (1.0 - a).sqrt() * noise


# ============================================================
# Dataset and train/validation split
# ============================================================

g = torch.Generator().manual_seed(SEED)

n_val = min(100, max(1, len(x) // 10))
train_set, val_set = random_split(
    TensorDataset(x),
    [len(x) - n_val, n_val],
    generator=g,
)

train_loader = DataLoader(
    train_set,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=False,
)

val_loader = DataLoader(
    val_set,
    batch_size=BATCH_SIZE,
    shuffle=False,
)


# ============================================================
# Training
# ============================================================

model = SpectrogramUNet(
    base=16,
    time_dim=128,
).to(device)

num_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

print(f"Total parameters: {num_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

best_val = float("inf")

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    train_count = 0

    for (clean,) in train_loader:
        clean = clean.to(device)
        b = clean.shape[0]

        # Each example gets a random noise level.
        t = torch.randint(0, TIMESTEPS, (b,), device=device)

        noise = torch.randn_like(clean)
        noisy = add_noise(clean, t, noise)

        # Predict the noise that was added.
        predicted_noise = model(noisy, t)
        loss = F.mse_loss(predicted_noise, noise)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        train_loss += loss.item() * b
        train_count += b

    train_loss /= train_count

    model.eval()
    val_loss = 0.0
    val_count = 0

    with torch.no_grad():
        for (clean,) in val_loader:
            clean = clean.to(device)
            b = clean.shape[0]

            t = torch.randint(0, TIMESTEPS, (b,), device=device)
            noise = torch.randn_like(clean)
            noisy = add_noise(clean, t, noise)

            predicted_noise = model(noisy, t)
            loss = F.mse_loss(predicted_noise, noise)

            val_loss += loss.item() * b
            val_count += b

    val_loss /= val_count

    print(
        f"Epoch {epoch}/{EPOCHS} | "
        f"train {train_loss:.5f} | val {val_loss:.5f}"
    )

    if val_loss < best_val:
        best_val = val_loss
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "base_channels": BASE_CHANNELS,
                "timesteps": TIMESTEPS,
                "best_val_loss": best_val,
            },
            CHECKPOINT_PATH,
        )


# ============================================================
# Generate a new spectrogram
# ============================================================

@torch.no_grad()
def generate(model, shape=(1, 1, 513, 296)):
    model.eval()

    # Begin with pure Gaussian noise.
    sample = torch.randn(shape, device=device)

    for step in reversed(range(TIMESTEPS)):
        t = torch.full(
            (shape[0],), step, device=device, dtype=torch.long
        )

        predicted_noise = model(sample, t)

        beta = betas[step]
        alpha = alphas[step]
        alpha_bar = alpha_bars[step]

        # DDPM reverse-process mean.
        sample = (
            sample
            - beta / torch.sqrt(1.0 - alpha_bar) * predicted_noise
        ) / torch.sqrt(alpha)

        # Add reverse-process noise except on the final step.
        if step > 0:
            sample = sample + torch.sqrt(
                beta * (1.0 - alpha_bars[step - 1])
                / (1.0 - alpha_bar)
            ) * torch.randn_like(sample)

    return sample.clamp(-1, 1)


checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])

generated = generate(model)[0, 0].cpu()

# Convert [-1, 1] back to dB [-100, 0].
generated_db = (generated + 1.0) * 50.0 - 100.0

np.save("generated_spectrogram.npy", generated_db.numpy())

plt.figure(figsize=(12, 5))
plt.imshow(
    generated_db.numpy(),
    origin="lower",
    aspect="auto",
    extent=[0, 296, 0, 11250],
    vmin=-100,
    vmax=0,
)
plt.xlabel("Frame")
plt.ylabel("Frequency (Hz)")
plt.title("Generated spectrogram")
plt.colorbar(label="Magnitude (dB)")
plt.tight_layout()
plt.savefig("generated_spectrogram.png", dpi=150)
plt.show()
