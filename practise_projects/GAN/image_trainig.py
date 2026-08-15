import torch
from torchvision.utils import save_image

generator.eval()

noise = torch.randn(16, 100).to(DEVICE)

with torch.no_grad():
    fake_images = generator(noise)

fake_images = fake_images.view(16, 1, 28, 28)

save_image(
    fake_images,
    "new_samples.png",
    normalize=True,
    nrow=4
)