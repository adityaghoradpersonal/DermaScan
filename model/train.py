import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd
from tqdm import tqdm
from efficientnet_pytorch import EfficientNet
from sklearn.model_selection import train_test_split

# ======================================================
# DEVICE
# ======================================================
device = "mps" if torch.backends.mps.is_available() else \
         "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ======================================================
# PATHS & HYPERPARAMETERS
# ======================================================
data_dir = "data"
metadata_path = os.path.join(data_dir, "HAM10000_metadata.csv")
image_dirs = [
    os.path.join(data_dir, "HAM10000_images_part_1"),
    os.path.join(data_dir, "HAM10000_images_part_2")
]

output_dir = "checkpoints_softmask"
os.makedirs(output_dir, exist_ok=True)

image_size = 128
batch_size = 32
num_epochs = 50
latent_dim = 64
learning_rate = 1e-4
beta = 0.25          # KL weight
lambda_recon = 1.0   # weight for reconstruction loss
lambda_cls = 1.0     # weight for classification loss

# ======================================================
# DATASET
# ======================================================
class HAMDataset(Dataset):
    def __init__(self, df, image_dirs, transform=None):
        self.df = df.reset_index(drop=True)
        self.image_dirs = image_dirs
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row["image_id"] + ".jpg"

        img_path = None
        for d in self.image_dirs:
            path = os.path.join(d, img_id)
            if os.path.exists(path):
                img_path = path
                break

        if img_path is None:
            raise FileNotFoundError(f"Image {img_id} not found in {self.image_dirs}")

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = int(row["label"])
        return image, label

# ======================================================
# LOAD METADATA & SPLIT
# ======================================================
df = pd.read_csv(metadata_path)

# Keep only the 7 main classes
df = df[df["dx"].isin(["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"])]

# Map classes to indices
class_to_idx = {cls: i for i, cls in enumerate(df["dx"].unique())}
df["label"] = df["dx"].map(class_to_idx)

# Stratified split: 80% train, 10% val, 10% test
train_df, temp_df = train_test_split(
    df, test_size=0.2, stratify=df["label"], random_state=42
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.5, stratify=temp_df["label"], random_state=42
)

print(f"Train size: {len(train_df)}")
print(train_df["dx"].value_counts())
print(f"\nVal size: {len(val_df)}")
print(val_df["dx"].value_counts())
print(f"\nTest size: {len(test_df)}")
print(test_df["dx"].value_counts())

# ======================================================
# TRANSFORMS & DATALOADERS
# ======================================================
transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),  # [0,1]
])

train_loader = DataLoader(
    HAMDataset(train_df, image_dirs, transform),
    batch_size=batch_size,
    shuffle=True,
    num_workers=0
)
val_loader = DataLoader(
    HAMDataset(val_df, image_dirs, transform),
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)
test_loader = DataLoader(
    HAMDataset(test_df, image_dirs, transform),
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)

# ======================================================
# MODEL: VAE + SOFT-MASK + CLASSIFIER
# ======================================================
class FusionSoftMaskModel(nn.Module):
    """
    1) VAE:
         - Encode original image with EfficientNet-B3
         - Latent z -> decode -> reconstruction
         - Reconstruction error -> soft mask (unsupervised lesion localization)
    2) Classification:
         - Apply soft mask to original image (lesion-focused image)
         - Feed masked image into EfficientNet-B3 again
         - Linear head over features -> 7-class logits
    """
    def __init__(self, latent_dim):
        super().__init__()

        # Shared EfficientNet-B3 backbone
        self.encoder = EfficientNet.from_pretrained("efficientnet-b3")
        self.encoder._fc = nn.Identity()
        self.enc_out = 1536  # feature size for B3

        # VAE latent space for original image
        self.fc_mu = nn.Linear(self.enc_out, latent_dim)
        self.fc_logvar = nn.Linear(self.enc_out, latent_dim)

        # VAE decoder start: 256 x 8 x 8
        self.fc_decode = nn.Linear(latent_dim, 256 * 8 * 8)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),  # 8 -> 16
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),   # 16 -> 32
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),    # 32 -> 64
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid()   # 64 -> 128
        )

        # Classifier head on top of EfficientNet features (for masked image)
        self.classifier = nn.Linear(self.enc_out, 7)

    # ---------- VAE branch ----------
    def encode(self, x):
        feats = self.encoder(x)          # (B, 1536)
        mu = self.fc_mu(feats)          # (B, latent_dim)
        logvar = self.fc_logvar(feats)  # (B, latent_dim)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        x = self.fc_decode(z)                   # (B, 256*8*8)
        x = x.view(-1, 256, 8, 8)              # (B, 256, 8, 8)
        x = self.decoder(x)                    # (B, 3, 128, 128)
        return x

    # ---------- Forward ----------
    def forward(self, x):
        # --- 1. VAE reconstruction from original image ---
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)  # (B, 3, H, W)

        # --- 2. Build soft mask from reconstruction error ---
        # per-pixel MSE across channels -> (B, 1, H, W)
        err = torch.mean((x - recon) ** 2, dim=1, keepdim=True)
        # normalize err to [0,1] per image
        err_min = err.view(err.size(0), -1).min(dim=1)[0].view(-1, 1, 1, 1)
        err_max = err.view(err.size(0), -1).max(dim=1)[0].view(-1, 1, 1, 1)
        soft_mask = (err - err_min) / (err_max - err_min + 1e-8)  # (B,1,H,W)

        # --- 3. Apply soft mask to original image (lesion-focused input) ---
        soft_mask_3 = soft_mask.repeat(1, 3, 1, 1)           # (B,3,H,W)
        masked_x = x * soft_mask_3                           # (B,3,H,W)

        # --- 4. Classification on masked image ---
        feats_masked = self.encoder(masked_x)                # (B,1536)
        logits = self.classifier(feats_masked)               # (B,7)

        return recon, soft_mask, logits, mu, logvar

# Instantiate model
model = FusionSoftMaskModel(latent_dim).to(device)
print("Model created.")

# ======================================================
# LOSSES & OPTIMIZER
# ======================================================
criterion_recon = nn.MSELoss()
criterion_cls = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# ======================================================
# TRAINING LOOP
# ======================================================
for epoch in range(1, num_epochs + 1):
    model.train()
    total_loss = 0.0
    total_recon = 0.0
    total_cls = 0.0
    total_kld = 0.0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}")

    for imgs, labels in pbar:
        imgs = imgs.to(device)
        labels = labels.to(device)

        recon, soft_mask, logits, mu, logvar = model(imgs)

        # VAE reconstruction loss
        recon_loss = criterion_recon(recon, imgs)

        # Classification loss
        cls_loss = criterion_cls(logits, labels)

        # KL divergence
        kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        # Total loss (multi-task)
        loss = lambda_recon * recon_loss + lambda_cls * cls_loss + beta * kld

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_recon += recon_loss.item()
        total_cls += cls_loss.item()
        total_kld += kld.item()

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "recon": f"{recon_loss.item():.4f}",
            "cls": f"{cls_loss.item():.4f}",
            "kld": f"{kld.item():.4f}"
        })

    n_batches = len(train_loader)
    print(
        f"Epoch {epoch} | "
        f"Loss: {total_loss/n_batches:.4f} | "
        f"Recon: {total_recon/n_batches:.4f} | "
        f"Cls: {total_cls/n_batches:.4f} | "
        f"KLD: {total_kld/n_batches:.4f}"
    )

    # Save checkpoint each epoch
    ckpt_path = os.path.join(output_dir, f"fusion_softmask_epoch_{epoch}.pth")
    torch.save(model.state_dict(), ckpt_path)

# Final save
final_path = os.path.join(output_dir, "fusion_softmask_final.pth")
torch.save(model.state_dict(), final_path)
print(f"\n Training complete — Model saved to {final_path}")
