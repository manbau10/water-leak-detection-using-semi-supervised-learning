"""Networks for Paper 3: the PANNs CNN14 trunk and the end-to-end ResNet on log mel."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import p3config as C


class _ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm2d(cout), nn.BatchNorm2d(cout)

    def forward(self, x, pool=2):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, pool) if pool > 1 else x


class PANNsCNN14Trunk(nn.Module):
    """PANNs CNN14 trunk, taking a 64 band log mel over 0 to 2,048 Hz directly."""

    def __init__(self):
        super().__init__()
        self.bn0 = nn.BatchNorm2d(C.N_MELS)
        chans = [(1, 64), (64, 128), (128, 256), (256, 512), (512, 1024), (1024, 2048)]
        self.blocks = nn.ModuleList([_ConvBlock(i, o) for i, o in chans])
        self.fc1 = nn.Linear(2048, 2048, bias=True)

    def forward(self, x):                            # batch x mel x time
        h = x.transpose(1, 2).unsqueeze(1)
        h = self.bn0(h.transpose(1, 3)).transpose(1, 3)
        for i, b in enumerate(self.blocks):
            h = b(h, pool=2 if i < 5 else 1)
            h = F.dropout(h, 0.2, self.training)
        h = h.mean(dim=3)
        h = (F.max_pool1d(h, 3, 1, 1) + F.avg_pool1d(h, 3, 1, 1)).mean(dim=2)
        return F.relu_(self.fc1(F.dropout(h, 0.5, self.training)))


def load_panns():
    model = PANNsCNN14Trunk()
    state = torch.load(C.WEIGHTS, map_location="cpu", weights_only=False)["model"]
    remap = {}
    for k, v in state.items():
        for i in range(1, 7):
            k = k.replace(f"conv_block{i}.", f"blocks.{i - 1}.")
        remap[k] = v
    model.load_state_dict(remap, strict=False)
    return model


@torch.no_grad()
def embed(trunk, X, dev, batch=64):
    out = []
    for i in range(0, len(X), batch):
        out.append(trunk(torch.from_numpy(X[i:i + batch]).to(dev)).float().cpu().numpy())
    return np.concatenate(out)


# ------------------------------------------------------------- end-to-end network

class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
                   if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(h)) + self.sc(x))


class ResNetSmall(nn.Module):
    """A small ResNet on log mel, the backbone type used by ESSM (Wang et al., 2025)."""

    def __init__(self, width=32, n_out=1, proj_dim=64):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(1, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        self.layers = nn.Sequential(BasicBlock(w, w, 1), BasicBlock(w, 2 * w, 2),
                                    BasicBlock(2 * w, 4 * w, 2), BasicBlock(4 * w, 8 * w, 2))
        self.dim = 8 * w
        self.head = nn.Linear(self.dim, n_out)
        self.proj = nn.Sequential(nn.Linear(self.dim, self.dim), nn.ReLU(), nn.Linear(self.dim, proj_dim))

    def features(self, x):                           # batch x mel x time
        h = self.layers(self.stem(x.unsqueeze(1)))
        return h.mean(dim=(2, 3))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


class ESSMNet(nn.Module):
    """The basic model of ESSM as published (Wang et al., 2025, Table 5 and Fig. 5).

    Conv 3x3@16 + max pooling (stride 1), three residual blocks (16, 32, 64 channels, stride 2),
    dropout 0.5 after the first convolution, after each block and before the output layer,
    global average pooling, one output (the two-way softmax of the paper is equivalent).
    """

    def __init__(self, p_drop=0.5):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
                                  nn.MaxPool2d(3, stride=1, padding=1))
        self.b1, self.b2, self.b3 = BasicBlock(16, 16, 2), BasicBlock(16, 32, 2), BasicBlock(32, 64, 2)
        self.drop = nn.Dropout(p_drop)
        self.head = nn.Linear(64, 1)
        self.dim = 64

    def features(self, x):
        h = self.drop(self.stem(x.unsqueeze(1)))
        h = self.drop(self.b1(h))
        h = self.drop(self.b2(h))
        h = self.drop(self.b3(h))
        return h.mean(dim=(2, 3))

    def forward(self, x):
        return self.head(self.drop(self.features(x))).squeeze(1)
