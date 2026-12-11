import torch.nn as nn

def weights(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight.data, 0.0, 0.02)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0)

class Generator(nn.Module):
    def __init__(self, latent_dim=128, channels=3, base=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, base*8, 4, 1, 0, bias=False), nn.BatchNorm2d(base*8), nn.ReLU(True),
            nn.ConvTranspose2d(base*8, base*4, 4, 2, 1, bias=False), nn.BatchNorm2d(base*4), nn.ReLU(True),
            nn.ConvTranspose2d(base*4, base*2, 4, 2, 1, bias=False), nn.BatchNorm2d(base*2), nn.ReLU(True),
            nn.ConvTranspose2d(base*2, base, 4, 2, 1, bias=False), nn.BatchNorm2d(base), nn.ReLU(True),
            nn.ConvTranspose2d(base, channels, 4, 2, 1, bias=False), nn.Tanh())
        self.apply(weights)
    def forward(self, z): return self.net(z)

class Critic(nn.Module):
    def __init__(self, channels=3, base=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, base, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base, base*2, 4, 2, 1, bias=False), nn.InstanceNorm2d(base*2, affine=True), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base*2, base*4, 4, 2, 1, bias=False), nn.InstanceNorm2d(base*4, affine=True), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base*4, base*8, 4, 2, 1, bias=False), nn.InstanceNorm2d(base*8, affine=True), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base*8, 1, 4, 1, 0))
        self.apply(weights)
    def forward(self, x): return self.net(x).flatten()
