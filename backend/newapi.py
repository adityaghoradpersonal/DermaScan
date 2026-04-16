import os
import io
import base64
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from efficientnet_pytorch import EfficientNet
import numpy as np
import matplotlib.cm as cm
import uvicorn
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Skin Lesion Classification + Explainability API",
    description="Upload a lesion image → classifier + reconstruction + heatmap.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = "mps" if torch.backends.mps.is_available() else \
         "cuda" if torch.cuda.is_available() else "cpu"

model_path = "checkpoints/fusion_final.pth"
image_size = 128
latent_dim = 64

CLASS_TO_IDX = {
    'bkl': 0, 'nv': 1, 'df': 2, 'mel': 3,
    'vasc': 4, 'bcc': 5, 'akiec': 6
}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}


# --------------------------------------------------------
# MODEL (same architecture used during training)
# --------------------------------------------------------
class FusionModel(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.encoder = EfficientNet.from_pretrained('efficientnet-b3')
        self.encoder._fc = nn.Identity()
        enc_out = 1536

        self.fc_mu = nn.Linear(enc_out, latent_dim)
        self.fc_logvar = nn.Linear(enc_out, latent_dim)

        self.fc_decode = nn.Linear(latent_dim, 256 * 8 * 8)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid()
        )

        self.classifier = nn.Linear(latent_dim, 7)

    def encode(self, x):
        feats = self.encoder(x)
        mu = self.fc_mu(feats)
        logvar = self.fc_logvar(feats)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        # Deterministic for inference
        return mu

    def decode(self, z):
        x = self.fc_decode(z)
        x = x.view(-1, 256, 8, 8)
        return self.decoder(x)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        class_out = self.classifier(z)
        return recon, class_out


# --------------------------------------------------------
# IMAGE TRANSFORMS
# --------------------------------------------------------
api_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor()
])


# --------------------------------------------------------
# LOAD MODEL
# --------------------------------------------------------
model = FusionModel(latent_dim).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
print("✅ Model Loaded Successfully")


# --------------------------------------------------------
# Convert tensor to Base64
# --------------------------------------------------------
def tensor_to_base64(img_tensor):
    img = img_tensor.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
    img = (img * 255).clip(0, 255).astype(np.uint8)
    pil_img = Image.fromarray(img)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------
# Soft mask (reconstruction error heatmap)
# --------------------------------------------------------
def make_softmask(img, recon):
    err = torch.mean((img - recon)**2, dim=1).detach().cpu().numpy()
    err = err.squeeze()
    # Normalize error to [0, 1]
    err = (err - err.min()) / (err.max() - err.min() + 1e-8)
    
    # Apply matplotlib 'hot' colormap (black -> red -> orange -> yellow -> white)
    colored_err = cm.hot(err)
    colored_err = (colored_err[:, :, :3] * 255).astype(np.uint8)

    heat = Image.fromarray(colored_err, mode='RGB')
    heat = heat.resize((image_size, image_size))

    buf = io.BytesIO()
    heat.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------
# API ENDPOINT
# --------------------------------------------------------
@app.post("/classify/")
async def classify_image(file: UploadFile = File(...)):

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except:
        return {"error": "Invalid image"}

    img_tensor = api_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        recon, class_out = model(img_tensor)

        probs = torch.softmax(class_out, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred].item()

    return {
        "class_name": IDX_TO_CLASS[pred],
        "class_id": pred,
        "confidence": f"{confidence:.4f}",
        "original_image_base64": tensor_to_base64(img_tensor),
        "reconstruction_base64": tensor_to_base64(recon),
        "softmask_base64": make_softmask(img_tensor, recon)
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
