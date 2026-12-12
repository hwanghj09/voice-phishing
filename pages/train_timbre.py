"""Train the live spectral mapper on synthetic source/filter pairs (CPU)."""

from pathlib import Path

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent.parent
BANDS = 32
# Synthetic vowel space. Each row gives the first three resonances in Hz.
VOWELS = torch.tensor([
    [730, 1220, 2630], [530, 1840, 2480], [300, 2340, 2990],
    [470, 850, 2410], [320, 900, 2200], [630, 1080, 2420],
    [390, 1400, 2330], [480, 1620, 2500], [690, 1710, 2500],
], dtype=torch.float32)
FREQ = 700 * (torch.exp(torch.linspace(0, np.log1p(8000 / 700), BANDS)) - 1)
OCTAVE = torch.log2((FREQ + 160) / 1160)


def envelope(centers, widths, levels, tilt):
    distance = (FREQ - centers.unsqueeze(-1)) / widths.unsqueeze(-1)
    # Combine resonances in power space with a broadband excitation floor.
    peaks = 10 ** (levels.unsqueeze(-1) / 10) / (1 + distance.square()).square()
    return 10 * torch.log10(1 + peaks.sum(dim=1)) - tilt * OCTAVE


def pairs(count):
    def random(width=1):
        return torch.rand(count, width)

    def vowel():
        return VOWELS[torch.randint(len(VOWELS), (count,))]

    # Include transitions, not just held vowel sounds.
    centers = torch.lerp(vowel(), vowel(), random())
    centers = torch.cat([centers, 3550 + 450 * random(), 4400 + 600 * random()], dim=1)
    centers *= 0.94 + 0.12 * random(5)
    widths = torch.tensor([95, 125, 165, 255, 340]) * (0.8 + 0.5 * random(5))
    levels = torch.tensor([21, 19, 16, 13, 10]) + 5 * (random(5) - 0.5)
    speech = envelope(centers * (0.83 + 0.38 * random()), widths, levels, 2 + 5 * random())

    # Virtual tract shapes, resonance widths and spectral slopes, in UI order.
    profiles = (
        ([1.02, 0.96, 0.94, 0.94, 0.98], 1.32, [1, 0, -2, -1, -2], 6.2),
        ([1.08, 1.12, 1.15, 1.10, 1.08], 0.88, [-1, 1, 3, 2, 1], 3.0),
        ([0.87, 0.86, 0.88, 0.89, 0.92], 1.02, [3, 0, 0, -2, -1], 5.5),
    )
    # Unvoiced consonants and noise should not acquire vowel resonances.
    voiced = (random() > 0.16).float()
    noise = (random() * 12 - 6) * OCTAVE + torch.randn_like(speech) * 2
    observed = voiced * speech + (1 - voiced) * noise + torch.randn_like(speech) * 2.2
    x = (observed - observed.mean(1, keepdim=True)) / 18
    targets = []
    for scale, width, boost, tilt in profiles:
        target = envelope(centers * torch.tensor(scale), widths * width, levels + torch.tensor(boost), tilt)
        delta = target - speech
        targets.append(voiced * (delta - delta.mean(1, keepdim=True)).clamp(-12, 12) / 12)
    return x, torch.cat(targets, dim=1)


def main():
    torch.manual_seed(1729)
    torch.set_num_threads(2)
    model = nn.Sequential(nn.Linear(BANDS, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                          nn.Linear(64, 3 * BANDS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 3200, eta_min=0.0002)
    test_x, test_y = pairs(2048)
    for step in range(3200):
        if step % 100 == 0:
            data, labels = pairs(8192)
        indices = torch.randint(len(data), (256,))
        loss = nn.functional.mse_loss(model(data[indices]), labels[indices])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()

    with torch.no_grad():
        error = (model(test_x) - test_y).square().mean().sqrt()
        baseline = test_y.square().mean().sqrt()
        print(f"Validation band RMSE: {error * 12:.2f} dB, bypass: {baseline * 12:.2f} dB")
        if not error < baseline * 0.7:
            raise ValueError("Insufficient improvement over unprocessed synthetic speech")
        # Out-major matrices followed by biases, matching the AudioWorklet.
        weights = torch.cat([parameter.flatten() for parameter in model.parameters()])
        weights.numpy().astype("<f4").tofile(ROOT / "live-timbre.bin")


if __name__ == "__main__":
    main()
