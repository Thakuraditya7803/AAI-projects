pip install torch torchvision matplotlib

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader
import os

# ==========================
# Configuration
# ==========================
BATCH_SIZE = 128
LATENT_DIM = 100
EPOCHS = 50
LEARNING_RATE = 0.0002
IMAGE_SIZE = 28 * 28

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("generated_images", exist_ok=True)

# ==========================
# Dataset
# ==========================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# ==========================
# Generator
# ==========================
class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(LATENT_DIM, 256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),

            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2),

            nn.Linear(1024, IMAGE_SIZE),
            nn.Tanh()
        )

    def forward(self, z):
        img = self.model(z)
        return img


# ==========================
# Discriminator
# ==========================
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(IMAGE_SIZE, 1024),
            nn.LeakyReLU(0.2),

            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2),

            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, img):
        return self.model(img)


# ==========================
# Initialize Models
# ==========================
generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

# ==========================
# Loss and Optimizers
# ==========================
criterion = nn.BCELoss()

optimizer_G = optim.Adam(
    generator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.5, 0.999)
)

optimizer_D = optim.Adam(
    discriminator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.5, 0.999)
)

# ==========================
# Training Loop
# ==========================
for epoch in range(EPOCHS):

    for batch_idx, (real_imgs, _) in enumerate(dataloader):

        batch_size = real_imgs.size(0)

        real_imgs = real_imgs.view(batch_size, -1).to(DEVICE)

        real_labels = torch.ones(batch_size, 1).to(DEVICE)
        fake_labels = torch.zeros(batch_size, 1).to(DEVICE)

        # ----------------------
        # Train Discriminator
        # ----------------------
        optimizer_D.zero_grad()

        real_output = discriminator(real_imgs)
        real_loss = criterion(real_output, real_labels)

        noise = torch.randn(batch_size, LATENT_DIM).to(DEVICE)
        fake_imgs = generator(noise)

        fake_output = discriminator(fake_imgs.detach())
        fake_loss = criterion(fake_output, fake_labels)

        d_loss = real_loss + fake_loss

        d_loss.backward()
        optimizer_D.step()

        # ----------------------
        # Train Generator
        # ----------------------
        optimizer_G.zero_grad()

        noise = torch.randn(batch_size, LATENT_DIM).to(DEVICE)

        generated_imgs = generator(noise)

        output = discriminator(generated_imgs)

        g_loss = criterion(output, real_labels)

        g_loss.backward()
        optimizer_G.step()

        if batch_idx % 100 == 0:
            print(
                f"Epoch [{epoch+1}/{EPOCHS}] "
                f"Batch [{batch_idx}/{len(dataloader)}] "
                f"D Loss: {d_loss.item():.4f} "
                f"G Loss: {g_loss.item():.4f}"
            )

    # Save generated samples after each epoch
    with torch.no_grad():
        sample_noise = torch.randn(64, LATENT_DIM).to(DEVICE)
        generated = generator(sample_noise)

        generated = generated.view(64, 1, 28, 28)

        save_image(
            generated,
            f"generated_images/epoch_{epoch+1}.png",
            normalize=True
        )

print("Training Complete!")



