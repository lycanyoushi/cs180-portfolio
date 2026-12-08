"""MNIST UNets following the Project 3 diagrams (28 -> 14 -> 7 -> 1)."""
import torch
from torch import nn
from torch.nn import functional as F


class Conv(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(nn.Conv2d(in_channels, out_channels, 3, 1, 1),
                         nn.BatchNorm2d(out_channels), nn.GELU())


class DownConv(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(nn.Conv2d(in_channels, out_channels, 3, 2, 1),
                         nn.BatchNorm2d(out_channels), nn.GELU())


class UpConv(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(nn.ConvTranspose2d(in_channels, out_channels, 4, 2, 1),
                         nn.BatchNorm2d(out_channels), nn.GELU())


class Flatten(nn.Sequential):
    def __init__(self):
        super().__init__(nn.AvgPool2d(7), nn.GELU())


class Unflatten(nn.Sequential):
    def __init__(self, channels):
        super().__init__(nn.ConvTranspose2d(channels, channels, 7, 7, 0),
                         nn.BatchNorm2d(channels), nn.GELU())


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(Conv(in_channels, out_channels), Conv(out_channels, out_channels))


class DownBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(DownConv(in_channels, out_channels), ConvBlock(out_channels, out_channels))


class UpBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(UpConv(in_channels, out_channels), ConvBlock(out_channels, out_channels))


class FCBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(nn.Linear(in_channels, out_channels), nn.GELU(),
                         nn.Linear(out_channels, out_channels))


class UnconditionalUNet(nn.Module):
    def __init__(self, in_channels=1, num_hiddens=128):
        super().__init__()
        d = num_hiddens
        self.conv = ConvBlock(in_channels, d)
        self.down1 = DownBlock(d, d)
        self.down2 = DownBlock(d, 2*d)
        self.flatten = Flatten()
        self.unflatten = Unflatten(2*d)
        self.up1 = UpBlock(4*d, d)
        self.up2 = UpBlock(2*d, d)
        self.out = nn.Sequential(ConvBlock(2*d, d), nn.Conv2d(d, in_channels, 3, 1, 1))

    def encode(self, x):
        if x.ndim != 4 or x.shape[1:] != (1, 28, 28):
            raise ValueError('Expected (B,1,28,28) MNIST tensors')
        a = self.conv(x)
        b = self.down1(a)
        c = self.down2(b)
        return a, b, c, self.unflatten(self.flatten(c))

    def forward(self, x):
        a, b, c, u = self.encode(x)
        u = self.up1(torch.cat((u, c), dim=1))
        u = self.up2(torch.cat((u, b), dim=1))
        return self.out(torch.cat((u, a), dim=1))


class TimeConditionalUNet(UnconditionalUNet):
    def __init__(self, in_channels=1, num_classes=10, num_hiddens=64):
        super().__init__(in_channels, num_hiddens)
        self.fc1_t = FCBlock(1, 2*num_hiddens)
        self.fc2_t = FCBlock(1, num_hiddens)

    def forward(self, x, t):
        a, b, c, u = self.encode(x)
        t = t.reshape(-1, 1).to(x)
        u = u * self.fc1_t(t)[:, :, None, None]
        u = self.up1(torch.cat((u, c), dim=1))
        u = u * self.fc2_t(t)[:, :, None, None]
        u = self.up2(torch.cat((u, b), dim=1))
        return self.out(torch.cat((u, a), dim=1))


class ClassConditionalUNet(TimeConditionalUNet):
    def __init__(self, in_channels=1, num_classes=10, num_hiddens=64):
        super().__init__(in_channels, num_classes, num_hiddens)
        self.num_classes = num_classes
        self.fc1_c = FCBlock(num_classes, 2*num_hiddens)
        self.fc2_c = FCBlock(num_classes, num_hiddens)

    def forward(self, x, c, t, mask=None):
        a, b, z, u = self.encode(x)
        t = t.reshape(-1, 1).to(x)
        onehot = F.one_hot(c.long(), self.num_classes).to(x)
        if mask is not None:
            onehot = onehot * mask.reshape(-1, 1).to(x)
        u = self.fc1_c(onehot)[:, :, None, None]*u + self.fc1_t(t)[:, :, None, None]
        u = self.up1(torch.cat((u, z), dim=1))
        u = self.fc2_c(onehot)[:, :, None, None]*u + self.fc2_t(t)[:, :, None, None]
        u = self.up2(torch.cat((u, b), dim=1))
        return self.out(torch.cat((u, a), dim=1))


def time_fm_forward(unet, x_1, num_ts=50):
    x_0 = torch.randn_like(x_1)
    t = torch.rand(len(x_1), device=x_1.device)
    tau = t[:, None, None, None]
    return F.mse_loss(unet((1-tau)*x_0+tau*x_1, t), x_1-x_0)


def class_fm_forward(unet, x_1, c, p_uncond=.1, num_ts=300):
    x_0 = torch.randn_like(x_1)
    t = torch.rand(len(x_1), device=x_1.device)
    tau = t[:, None, None, None]
    mask = (torch.rand(len(x_1), device=x_1.device) >= p_uncond).to(x_1)
    return F.mse_loss(unet((1-tau)*x_0+tau*x_1, c, t, mask), x_1-x_0)


@torch.inference_mode()
def time_fm_sample(unet, img_wh=(28, 28), num_ts=50, seed=180, count=40):
    unet.eval()
    device = next(unet.parameters()).device
    x = torch.randn(count, 1, *img_wh, generator=torch.Generator(device=device).manual_seed(seed), device=device)
    for i in range(num_ts):
        x = x + unet(x, torch.full((count,), i/num_ts, device=device))/num_ts
    return x


@torch.inference_mode()
def class_fm_sample(unet, c, img_wh=(28, 28), num_ts=300, guidance_scale=5., seed=180):
    unet.eval()
    device = next(unet.parameters()).device
    c = c.to(device)
    x = torch.randn(len(c), 1, *img_wh, generator=torch.Generator(device=device).manual_seed(seed), device=device)
    caches = [x.clone()]
    for i in range(num_ts):
        t = torch.full((len(c),), i/num_ts, device=device)
        vc = unet(x, c, t, torch.ones_like(c))
        vu = unet(x, c, t, torch.zeros_like(c))
        x = x + (vu + guidance_scale*(vc-vu))/num_ts
        if (i+1) % max(1, num_ts//10) == 0:
            caches.append(x.clone())
    return x, torch.stack(caches, dim=1)
