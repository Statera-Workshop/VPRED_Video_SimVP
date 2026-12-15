"""vidpred.py - video frame prediction on KITTI-MOTS (48 x 160 grayscale), first-pass convergence check (S).

    python p1/vidpred.py --model convlstm      # convlstm | predrnn | simvp | phydnet
4 observed frames -> 4 future frames. Train sequences 0000-0015, test 0016-0020. Loss / metric: per-pixel MSE.
"Chance" = MSE of predicting the mean training frame; the copy-last-frame MSE is reported in the notes.
Pass: loss decreased and test MSE < mean-frame MSE.
Compact Workshop implementations of the core of each paper:
  convlstm  ConvLSTM encoder-forecaster (Shi et al. 2015), 2 layers, 64 ch, on a stride-2 feature map
  predrnn   PredRNN ST-LSTM with the zigzag spatiotemporal memory (Wang et al. 2017), 2 layers
  simvp     SimVP (Gao et al. 2022): CNN encoder, translator over stacked time channels, CNN decoder
  phydnet   PhyDNet (Le Guen & Thome 2020): PhyCell (physical conv + correction gate) + ConvLSTM branch;
            the moment-matrix constraint on the PhyCell filters is not used (Workshop simplification)
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Run, device, load_npz, loss_decreased, seed_all  # noqa: E402

TIN, TOUT, CH = 4, 4, 64


def windows(dev, split, stride):
    z = load_npz("kmots_frames.npz")
    seqs = json.loads(str(z["meta"]))["seqs"]
    out = []
    for s in seqs:
        if (int(s) <= 15) != (split == "train"):
            continue
        f = torch.from_numpy(z[f"seq_{s}"]).float().div(255)
        for t in range(0, len(f) - TIN - TOUT + 1, stride):
            out.append(f[t:t + TIN + TOUT])
    return torch.stack(out).unsqueeze(2).to(dev)                  # [N, 8, 1, 48, 160]


class Enc(nn.Module):
    def __init__(self):
        super().__init__()
        self.n = nn.Sequential(nn.Conv2d(1, CH, 3, 2, 1), nn.LeakyReLU(0.2), nn.Conv2d(CH, CH, 3, 1, 1),
                               nn.LeakyReLU(0.2))

    def forward(self, x):
        return self.n(x)


class Dec(nn.Module):
    def __init__(self, cin=CH):
        super().__init__()
        self.n = nn.Sequential(nn.ConvTranspose2d(cin, CH, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv2d(CH, 1, 3, 1, 1))

    def forward(self, h):
        return torch.sigmoid(self.n(h))


class ConvLSTMCell(nn.Module):
    def __init__(self, cin, ch):
        super().__init__()
        self.c = nn.Conv2d(cin + ch, 4 * ch, 3, padding=1)

    def forward(self, x, hc):
        h, c = hc
        i, f, g, o = self.c(torch.cat([x, h], 1)).chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        return torch.sigmoid(o) * torch.tanh(c), c


class STLSTMCell(nn.Module):
    """PredRNN spatiotemporal LSTM: standard memory c (temporal) + spatiotemporal memory m (zigzag)."""

    def __init__(self, cin, ch):
        super().__init__()
        self.x = nn.Conv2d(cin, 7 * ch, 3, padding=1)
        self.h = nn.Conv2d(ch, 4 * ch, 3, padding=1)
        self.m = nn.Conv2d(ch, 3 * ch, 3, padding=1)
        self.o = nn.Conv2d(2 * ch, ch, 3, padding=1)
        self.l = nn.Conv2d(2 * ch, ch, 1)

    def forward(self, x, h, c, m):
        xi, xf, xg, xi2, xf2, xg2, xo = self.x(x).chunk(7, 1)
        hi, hf, hg, ho = self.h(h).chunk(4, 1)
        mi, mf, mg = self.m(m).chunk(3, 1)
        c = torch.sigmoid(xf + hf) * c + torch.sigmoid(xi + hi) * torch.tanh(xg + hg)
        m = torch.sigmoid(xf2 + mf) * m + torch.sigmoid(xi2 + mi) * torch.tanh(xg2 + mg)
        cm = torch.cat([c, m], 1)
        h = torch.sigmoid(xo + ho + self.o(cm)) * torch.tanh(self.l(cm))
        return h, c, m


class PhyCell(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.phi = nn.Sequential(nn.GroupNorm(8, ch), nn.Conv2d(ch, ch, 7, padding=3), nn.Conv2d(ch, ch, 1))
        self.k = nn.Conv2d(2 * ch, ch, 3, padding=1)

    def forward(self, x, h):
        ht = h + self.phi(h)                                          # physical prediction
        kg = torch.sigmoid(self.k(torch.cat([x, ht], 1)))              # correction gain
        return ht + kg * (x - ht)


class Recurrent(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.enc, self.dec = Enc(), Dec(CH if kind != "phydnet" else CH)
        if kind == "convlstm":
            self.cells = nn.ModuleList([ConvLSTMCell(CH, CH), ConvLSTMCell(CH, CH)])
        elif kind == "predrnn":
            self.cells = nn.ModuleList([STLSTMCell(CH, CH), STLSTMCell(CH, CH)])
        else:
            self.phy = PhyCell(CH)
            self.cells = nn.ModuleList([ConvLSTMCell(CH, CH)])

    def forward(self, x):                                              # x [B, TIN, 1, H, W]
        z0 = self.enc(x[:, 0])
        zeros = torch.zeros_like(z0)
        st = [(zeros, zeros) for _ in self.cells]
        m, hp = zeros, zeros
        outs, frame = [], None
        for t in range(TIN + TOUT - 1):
            inp = x[:, t] if t < TIN else frame
            e = self.enc(inp)
            if self.kind == "predrnn":
                hin = e
                new = []
                for cell, (h, c) in zip(self.cells, st):
                    h, c, m = cell(hin, h, c, m)
                    new.append((h, c))
                    hin = h
                st, top = new, hin
            elif self.kind == "convlstm":
                hin = e
                new = []
                for cell, hc in zip(self.cells, st):
                    hc = cell(hin, hc)
                    new.append(hc)
                    hin = hc[0]
                st, top = new, hin
            else:
                hp = self.phy(e, hp)
                st = [self.cells[0](e, st[0])]
                top = hp + st[0][0]
            frame = self.dec(top)
            if t >= TIN - 1:
                outs.append(frame)
        return torch.stack(outs, 1)


class SimVP(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(1, CH, 3, 2, 1), nn.GroupNorm(8, CH), nn.SiLU(),
                                 nn.Conv2d(CH, CH, 3, 1, 1), nn.GroupNorm(8, CH), nn.SiLU())
        c = TIN * CH
        blk = lambda: nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=8), nn.GroupNorm(8, c), nn.SiLU())
        self.tr = nn.Sequential(*[blk() for _ in range(4)], nn.Conv2d(c, TOUT * CH, 1))
        self.dec = nn.Sequential(nn.ConvTranspose2d(CH, CH, 4, 2, 1), nn.SiLU(), nn.Conv2d(CH, 1, 3, 1, 1))

    def forward(self, x):
        b = x.shape[0]
        e = self.enc(x.flatten(0, 1))                                    # [B*T, CH, 24, 80]
        hh, ww = e.shape[-2:]
        z = self.tr(e.view(b, TIN * CH, hh, ww)).view(b * TOUT, CH, hh, ww)
        return torch.sigmoid(self.dec(z)).view(b, TOUT, 1, *x.shape[-2:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["convlstm", "predrnn", "simvp", "phydnet"])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-min", type=float, default=90)
    a = ap.parse_args()
    seed_all()
    dev = device()
    tr, te = windows(dev, "train", 1), windows(dev, "test", 4)
    net = (SimVP() if a.model == "simvp" else Recurrent(a.model)).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    run = Run(f"vid_{a.model}", "VIDPRED", "S-train", a.max_min)
    for step in range(1, a.steps + 1):
        x = tr[torch.randint(0, len(tr), (a.bs,), device=dev)]
        loss = F.mse_loss(net(x[:, :TIN]), x[:, TIN:])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            run.log(step, stopped="time cap")
            break
    net.eval()
    with torch.no_grad():
        mse = sum(F.mse_loss(net(te[i:i + 64, :TIN]), te[i:i + 64, TIN:], reduction="sum").item()
                  for i in range(0, len(te), 64)) / te[:, TIN:].numel()
        mean_frame = tr[:, :].mean((0, 1), keepdim=True)
        chance = F.mse_loss(mean_frame.expand_as(te[:, TIN:]), te[:, TIN:]).item()
        copy = F.mse_loss(te[:, TIN - 1:TIN].expand_as(te[:, TIN:]), te[:, TIN:]).item()
    conv = loss_decreased(run)
    ok = conv and mse < chance
    reason = "converged, below mean-frame MSE" if ok else ("loss did not decrease" if not conv else
                                                          "MSE not below mean-frame MSE")
    run.finish("pass" if ok else "fail", reason, "test MSE", mse, chance,
               f"copy-last-frame MSE {copy:.5f} (strong baseline, not the pass rule); train windows {len(tr)}, "
               f"test {len(te)}; steps {step}")


if __name__ == "__main__":
    main()
