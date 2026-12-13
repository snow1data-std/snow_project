"""1D-CNN over the window's day vectors (channels x days). Trained for a fixed number of epochs."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class BatchWindows(Dataset):
    def __init__(self, windows, indices, target):
        self.windows, self.indices, self.target = windows, indices, target

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = self.indices[index]
        return row, np.float32(self.target[row])

    def collate(self, rows):
        idx, y = zip(*rows)
        return torch.from_numpy(self.windows.sequence(list(idx))), torch.tensor(y)


def network(features, cfg):
    a, b = cfg["channels"]
    k = cfg["kernel"]
    if k < 1 or k % 2 == 0:
        raise ValueError("CNN kernel must be a positive odd integer")
    return nn.Sequential(nn.Conv1d(features * 2, a, k, padding=k//2), nn.BatchNorm1d(a), nn.ReLU(),
                         nn.Conv1d(a, b, k, padding=k//2), nn.BatchNorm1d(b), nn.ReLU(),
                         nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(b, 1))


def transform(x, mean, scale):
    valid = torch.isfinite(x)
    return torch.cat((torch.where(valid, (x - mean) / scale, 0), valid.to(x.dtype)), dim=1)


def predict(model, loader, mean, scale, device):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(transform(x.to(device), mean, scale)).sigmoid().cpu().numpy().ravel()
                               for x, _ in loader])


def fit(windows, train, test, target, settings, seed, device):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    def loader(index, shuffle=False):
        dataset = BatchWindows(windows, index, target)
        return DataLoader(dataset, batch_size=settings["batch_size"], shuffle=shuffle,
                          collate_fn=dataset.collate, generator=torch.Generator().manual_seed(seed))
    # per-channel standardisation from the training windows only
    total = squares = count = 0
    for x, _ in loader(train):
        present = torch.isfinite(x)
        clean = torch.where(present, x.double(), 0)
        count += present.sum(dim=(0, 2), keepdim=True)
        total += clean.sum(dim=(0, 2), keepdim=True)
        squares += clean.square().sum(dim=(0, 2), keepdim=True)
    mean = total / count.clamp(min=1)
    var = (squares / count.clamp(min=1) - mean.square()).clamp(min=0)
    scale = torch.where(var.gt(0), var.sqrt(), 1)
    mean, scale = mean.float().to(device), scale.float().to(device)
    net = network(len(windows.channels), settings).to(device)
    y = target[train]
    weight = torch.tensor((y == 0).sum() / (y == 1).sum(), dtype=torch.float32, device=device)
    loss = nn.BCEWithLogitsLoss(pos_weight=weight)
    opt = torch.optim.Adam(net.parameters(), lr=settings["learning_rate"])
    train_loader, history = loader(train, True), []
    for epoch in range(1, settings["epochs"] + 1):
        net.train()
        train_loss = 0
        for x, label in train_loader:
            opt.zero_grad()
            singleton = x.shape[0] * x.shape[-1] == 1
            if singleton:
                net.eval()
            logits = net(transform(x.to(device), mean, scale)).flatten()
            if singleton:
                net.train()
            value = loss(logits, label.to(device))
            value.backward()
            opt.step()
            train_loss += value.item() * len(label)
        history.append(dict(epoch=epoch, train_loss=train_loss / len(train)))
    test_loader = loader(test)
    probs = predict(net, test_loader, mean, scale, device)
    state = {"model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
             "mean": mean.cpu(), "scale": scale.cpu(), "cnn": settings}
    return probs, state, history, test_loader
