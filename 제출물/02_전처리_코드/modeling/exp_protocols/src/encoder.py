"""Shared, frozen two-branch encoder in front of LR / RF / XGBoost / 1D-CNN.
(tabular run = weather branch only; tabular_image run = weather + image branches)

    raw day vector ─┬─ weather (C values + C missing masks) ─ WeatherBranch ─ w_00..w_{dw-1}
                    └─ image   (E values + E missing masks) ─ ImageBranch   ─ i_00..i_{di-1}  (0 on days without image)
                                                                             + img_present (1/0)
    day vector  = [w, i, img_present]                      -> (N, dw+di+1, days)
      1D-CNN    : the day vectors as a time series
      LR/RF/XGB : the day vectors pooled over the window (mean/max/min/last) or flattened (lag)

Training protocol (per fold, label-free):
  1. Each branch is pretrained separately by masked reconstruction (random inputs hidden, decoder restores them).
     WeatherBranch uses only the raw days covered by the fold's TRAIN windows.
     ImageBranch uses image days chosen by encoder.image_fit_scope:
        "train" - image days inside the TRAIN windows only (strict)
        "all"   - every image day in the submission, labels never used (transductive; report it)
     A branch with no rows to fit stays at its seeded random initialisation (a fixed random projection).
  2. Both branches are then FROZEN. Downstream models only ever see the fixed vectors, so the four
     models are compared on identical inputs; no model can update the encoder.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from src.data import FORBIDDEN, read, times

DEFAULTS = dict(weather_dim=16, image_dim=8, hidden=32,
                tabular_pool=["mean", "max", "min", "last"], mask_ratio=0.15,
                epochs=5, batch_size=1024, learning_rate=0.001, max_fit_rows=200000,
                image_epochs=200, image_batch_size=64, image_fit_scope="train")
POOLS = {"mean": lambda s: s.mean(axis=2), "max": lambda s: s.max(axis=2),
         "min": lambda s: s.min(axis=2), "last": lambda s: s[:, :, -1], "std": lambda s: s.std(axis=2)}


def settings(cfg):
    merged = {**DEFAULTS, **(cfg.get("encoder") or {})}
    if not set(merged["tabular_pool"]) <= POOLS.keys():
        raise ValueError(f"encoder.tabular_pool must be a subset of {sorted(POOLS)}")
    if merged["image_fit_scope"] not in {"train", "all"}:
        raise ValueError("encoder.image_fit_scope must be train or all")
    return merged


class Branch(nn.Module):
    def __init__(self, n_in, hidden, dim):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(2 * n_in, hidden), nn.GELU(), nn.Linear(hidden, dim), nn.LayerNorm(dim))
        self.decode = nn.Linear(dim, n_in)

    def forward(self, z, mask):
        return self.encode(torch.cat((z, mask), -1))


def stats(rows):
    observed = np.isfinite(rows)
    count = observed.sum(0)
    mean = np.where(count > 0, np.nansum(rows, 0) / np.maximum(count, 1), 0) if len(rows) else np.zeros(rows.shape[1])
    var = (np.where(count > 0, np.nansum((rows - mean) ** 2, 0) / np.maximum(count, 1), 1)
           if len(rows) else np.ones(rows.shape[1]))
    return mean.astype(np.float32), np.where(var > 0, np.sqrt(var), 1).astype(np.float32)


def standardize(raw, mean, scale):
    mask = torch.isfinite(raw)
    return torch.where(mask, (raw - mean) / scale, 0), mask.float()


def pretrain(rows, hidden, dim, epochs, batch, s, seed, device, name):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Branch(rows.shape[1], hidden, dim).to(device)
    mean, scale = stats(rows)
    history = []
    if len(rows):
        x, m = standardize(torch.from_numpy(rows.astype(np.float32)), torch.from_numpy(mean), torch.from_numpy(scale))
        opt = torch.optim.Adam(net.parameters(), lr=s["learning_rate"])
        for epoch in range(1, epochs + 1):
            net.train()
            order = torch.from_numpy(rng.permutation(len(x)))
            total = 0.0
            for start in range(0, len(x), batch):
                b = order[start:start + batch]
                xb, mb = x[b].to(device), m[b].to(device)
                keep = mb * ~((torch.rand_like(mb) < s["mask_ratio"]) & mb.bool())
                loss = ((net.decode(net(xb * keep, keep)) - xb).square() * mb).sum() / mb.sum().clamp(min=1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            history.append(dict(branch=name, epoch=epoch, reconstruction_loss=total / len(x), fit_rows=len(x)))
    else:
        history.append(dict(branch=name, epoch=0, reconstruction_loss=np.nan, fit_rows=0))
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)  # frozen from here on
    return net, mean, scale, history


def window_days(windows, indices):
    """Raw day rows covered by the given windows (never days after the last window end)."""
    rows = []
    pos = windows.samples.iloc[indices][["region", "position"]].to_numpy(dtype=int)
    for region in np.unique(pos[:, 0]):
        ends = pos[pos[:, 0] == region, 1]
        used = np.zeros(len(windows.regions[region]), dtype=bool)
        for back in range(windows.days):
            used[ends - back] = True
        rows.append(windows.regions[region][used])
    return np.concatenate(rows) if rows else np.empty((0, len(windows.channels)), np.float32)


def encode_rows(rows, n_weather, weather, image, device, chunk=262144):
    """Raw day rows (N, weather [+ image] channels) -> frozen day vectors [w, i, img_present]."""
    w, parts_all = n_weather, []
    with torch.inference_mode():
        for start in range(0, len(rows), chunk):
            raw = torch.from_numpy(np.ascontiguousarray(rows[start:start + chunk], dtype=np.float32))
            net, mean, scale = weather
            parts = [net(*[t.to(device) for t in standardize(raw[:, :w], mean, scale)]).cpu()]
            if image:
                net, mean, scale = image
                img = raw[:, w:]
                present = torch.isfinite(img).any(-1, keepdim=True).float()
                vec = net(*[t.to(device) for t in standardize(img, mean, scale)]).cpu()
                parts += [vec * present, present]
            parts_all.append(torch.cat(parts, -1).numpy().astype(np.float32))
    if not parts_all:
        return np.empty((0, 0), np.float32)
    return np.concatenate(parts_all)


def load(path, device="cpu"):
    """Reload a saved fold encoder (weights_only=True) -> (weather, image or None, settings, n_weather, input_order).

    Re-encode new raw day rows with: encode_rows(rows, n_weather, weather, image, device)
    where rows follow `input_order` (weather features first, then img_* columns).
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    s, n_weather = state["encoder"], state["n_weather"]
    branches = {}
    for name, dim in [("weather", s["weather_dim"]), ("image", s["image_dim"])]:
        if name not in state:
            continue
        part = state[name]
        n_in = n_weather if name == "weather" else state["n_image"]
        net = Branch(n_in, s["hidden"], dim)
        net.load_state_dict(part["model"])
        net.to(device).eval()
        branches[name] = (net, part["mean"].float(), part["scale"].float())
    return branches["weather"], branches.get("image"), s, n_weather, state["input_order"]


class EncodedWindows:
    """Drop-in replacement for Windows whose channels are the frozen encoder outputs."""

    def __init__(self, windows, n_weather, branches, s, device):
        self.base, self.n_weather, self.device = windows, n_weather, device
        self.samples, self.days, self.excluded_lookback = windows.samples, windows.days, windows.excluded_lookback
        self.weather, self.image = branches["weather"], branches.get("image")
        self.channels = [f"w_{j:02d}" for j in range(s["weather_dim"])]
        if self.image:
            self.channels += [f"i_{j:02d}" for j in range(s["image_dim"])] + ["img_present"]
        self.pools = list(s["tabular_pool"])
        self.features = {c: self.pools for c in self.channels}
        # The branches act on each day independently, so every day is encoded once per fold
        # and windows are cut from the encoded days (same values as encoding window by window).
        self.flat = self.encode(windows.flat)

    def encode(self, rows, chunk=262144):
        return encode_rows(rows, self.n_weather, self.weather, self.image, self.device, chunk)

    def sequence(self, indices):
        return self.base.gather(self.flat, indices)  # N, channels, T

    def tabular(self, indices, representation):
        if representation not in {"lag", "statistics"}:
            raise ValueError("representation must be lag or statistics")
        indices = np.asarray(indices)
        if representation == "lag":
            names = [f"{c}_lag_{lag}" for c in self.channels
                     for lag in range(self.days - 1 + self.base.horizon, self.base.horizon - 1, -1)]
        else:
            names = [f"{c}_{p}" for p in self.pools for c in self.channels]
        batches = []
        for start in range(0, len(indices), 65536):
            seq = self.sequence(indices[start:start + 65536])
            batches.append(seq.reshape(len(seq), -1) if representation == "lag"
                           else np.concatenate([POOLS[p](seq) for p in self.pools], axis=1))
        if not batches:
            return np.empty((0, len(names)), dtype=np.float32), names
        return np.concatenate(batches), names


def wrap(windows, n_weather, train, cfg, device):
    s = settings(cfg)
    seed = cfg["seed"]
    covered = window_days(windows, train)
    weather_rows = covered[:, :n_weather]
    if len(weather_rows) > s["max_fit_rows"]:
        weather_rows = weather_rows[np.random.default_rng(seed).choice(len(weather_rows), s["max_fit_rows"], replace=False)]
    net, mean, scale, history = pretrain(weather_rows, s["hidden"], s["weather_dim"], s["epochs"], s["batch_size"],
                                         s, seed, device, "weather")
    branches = {"weather": (net, torch.from_numpy(mean), torch.from_numpy(scale))}
    # Tensors (not NumPy arrays) so the checkpoint reloads with torch.load(..., weights_only=True).
    state = dict(frozen=True, n_weather=n_weather, n_image=len(windows.channels) - n_weather, encoder=dict(s),
                 input_order=list(windows.channels),
                 weather=dict(model=net.state_dict(), mean=torch.from_numpy(mean), scale=torch.from_numpy(scale)))
    if len(windows.channels) > n_weather:
        source = covered if s["image_fit_scope"] == "train" else np.concatenate(windows.regions)
        image_rows = source[:, n_weather:]
        image_rows = image_rows[np.isfinite(image_rows).any(1)]
        net, mean, scale, more = pretrain(image_rows, s["hidden"], s["image_dim"], s["image_epochs"],
                                          s["image_batch_size"], s, seed + 1, device, "image")
        history += more
        branches["image"] = (net, torch.from_numpy(mean), torch.from_numpy(scale))
        state["image"] = dict(model=net.state_dict(), mean=torch.from_numpy(mean), scale=torch.from_numpy(scale),
                              fit_rows=len(image_rows), fit_scope=s["image_fit_scope"])
    return EncodedWindows(windows, n_weather, branches, s, device), state, history


def read_image(base, spec, timezone):
    """Image features per dong and observation time -> one row per dong-day (mean of usable scenes).

    Required: dong_code, observed_at and feature columns (spec.columns or spec.prefix).
    Optional available_at: scenes released after the end of their observation day are dropped.
    """
    frame = read(base / spec["path"], spec.get("mapping", {}))
    cols = list(spec.get("columns") or [c for c in frame if c.startswith(spec.get("prefix", "emb_"))])
    if not cols or any(FORBIDDEN.search(c) for c in cols):
        raise ValueError("Image feature columns are missing or look like labels")
    frame["dong_code"] = frame.dong_code.astype(str)
    observed = times(frame.observed_at, timezone)
    frame["date"] = observed.dt.normalize()
    valid = observed.notna()
    if "available_at" in frame:
        available = times(frame.available_at, timezone)
        valid &= available.ge(observed) & available.lt(frame.date + pd.Timedelta(days=1))
    frame = frame.loc[valid, ["dong_code", "date", *cols]]
    frame[cols] = frame[cols].apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)
    daily = frame.groupby(["dong_code", "date"], as_index=False)[cols].mean()
    names = [f"img_{c}" for c in cols]
    return names, daily.rename(columns=dict(zip(cols, names)))


def image_days_in_window(samples, daily, days, horizon):
    """Number of days with any usable image feature inside each sample's input window.

    Computed from the image table itself, NOT from the model's input channels, so the tabular run
    (--no-image) and the tabular_image run mark exactly the same evaluation rows. The window of a
    sample dated d covers d-(days-1+horizon) .. d-horizon, the same days Windows feeds the model.
    """
    out = np.zeros(len(samples), dtype=int)
    if daily is None or daily.empty:
        return out
    cols = [c for c in daily if c not in ("dong_code", "date")]
    has = daily.loc[daily[cols].notna().any(axis=1), ["dong_code", "date"]]
    keys = pd.MultiIndex.from_frame(has.drop_duplicates())
    codes = samples.dong_code.astype(str).to_numpy()
    for back in range(horizon, horizon + days):
        day = samples.sample_date - pd.Timedelta(days=back)
        out += pd.MultiIndex.from_arrays([codes, day]).isin(keys).astype(int)
    return out


def image_coverage(frame, daily, names):
    """How the image table joins the team table (same dong_code AND date). Zero matches is an error."""
    has = daily.loc[daily[names].notna().any(axis=1)]
    team = pd.MultiIndex.from_frame(frame[["dong_code", "date"]].astype({"dong_code": str}))
    joined = pd.MultiIndex.from_frame(has[["dong_code", "date"]]).isin(team)
    image_dongs, team_dongs = set(has.dong_code), set(frame.dong_code.astype(str))
    lengths = lambda codes: ",".join(str(n) for n in sorted({len(c) for c in codes}))
    row = dict(image_dong_days=len(has), matched_dong_days=int(joined.sum()),
               image_dongs=len(image_dongs), matched_dongs=len(image_dongs & team_dongs),
               image_code_lengths=lengths(image_dongs), team_code_lengths=lengths(team_dongs),
               image_first=has.date.min(), image_last=has.date.max(),
               unmatched_examples=" ".join(sorted(image_dongs - team_dongs)[:5]))
    return row
