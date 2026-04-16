import os
import io
import base64
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from efficientnet_pytorch import EfficientNet
import numpy as np
import uvicorn
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse # <--- Added this import

app = FastAPI(
    title="Skin Lesion Classification + Explainability API",
    description="Upload a lesion image -> classifier + reconstruction + heatmap.",
)

device = "mps" if torch.backends.mps.is_available() else \
         "cuda" if torch.cuda.is_available() else "cpu"

# Ensure this path is correct relative to where you run the script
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
# We add a try/except block here so the API doesn't crash if the path is wrong
try:
    model = FusionModel(latent_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"✅ Model Loaded Successfully on {device}")
except FileNotFoundError:
    print(f"❌ Error: Model file not found at {model_path}. Please check the path.")
    # We don't exit, so you can still run the server and see the 404 error if needed


# --------------------------------------------------------
# HELPER: Convert tensor to Base64
# --------------------------------------------------------
def tensor_to_base64(img_tensor):
    img = img_tensor.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
    img = (img * 255).clip(0, 255).astype(np.uint8)
    pil_img = Image.fromarray(img)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------
# HELPER: Soft mask (reconstruction error heatmap)
# --------------------------------------------------------
def make_softmask(img, recon):
    err = torch.mean((img - recon)**2, dim=1).detach().cpu().numpy()
    err = err.squeeze()
    # Normalize error to 0-255 for visualization
    err = (err - err.min()) / (err.max() - err.min() + 1e-8)
    err = (err * 255).astype(np.uint8)

    # Convert to heatmap using PIL (L mode to colored map is complex in pure PIL, 
    # keeping it grayscale or applying a simple colormap logic is better. 
    # Here we keep grayscale for simplicity and speed)
    heat = Image.fromarray(err)
    heat = heat.resize((image_size, image_size))

    buf = io.BytesIO()
    heat.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------
# API ENDPOINT (Now returns HTML)
# --------------------------------------------------------
@app.post("/classify/", response_class=HTMLResponse)
async def classify_image(file: UploadFile = File(...)):

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        return HTMLResponse(content=f"<h1>Error: Invalid image file. {e}</h1>", status_code=400)

    img_tensor = api_transform(image).unsqueeze(0).to(device)

    # 1. Inference
    with torch.no_grad():
        recon, class_out = model(img_tensor)
        probs = torch.softmax(class_out, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_idx].item()

    # 2. Prepare Data for HTML
    class_name = IDX_TO_CLASS[pred_idx]
    
    # Get the Base64 strings to embed in the HTML
    b64_original = tensor_to_base64(img_tensor)
    b64_recon = tensor_to_base64(recon)
    b64_mask = make_softmask(img_tensor, recon)

    # 3. HTML Template
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Lesion Analysis Results</title>
        <style>
            body {{
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background-color: #f4f4f9;
                color: #333;
                text-align: center;
                padding: 40px;
            }}
            .card {{
                background: white;
                max-width: 800px;
                margin: 0 auto;
                padding: 30px;
                border-radius: 12px;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            }}
            .result-header {{
                margin-bottom: 30px;
                border-bottom: 2px solid #eee;
                padding-bottom: 20px;
            }}
            .class-name {{
                color: #2c3e50;
                font-size: 2em;
                margin: 0;
            }}
            .confidence {{
                color: #7f8c8d;
                font-size: 1.2em;
            }}
            .image-row {{
                display: flex;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 20px;
            }}
            .image-box {{
                flex: 1;
                min-width: 200px;
                background: #fff;
                border: 1px solid #ddd;
                border-radius: 8px;
                padding: 10px;
            }}
            img {{
                width: 100%;
                height: auto;
                border-radius: 4px;
            }}
            h3 {{ margin-top: 0; color: #555; font-size: 1em; text-transform: uppercase; letter-spacing: 1px; }}
        </style>
    </head>
    <body>
        <div class="card">
            <div class="result-header">
                <h3>Prediction Result</h3>
                <h1 class="class-name">{class_name.upper()}</h1>
                <p class="confidence">Confidence: {confidence*100:.2f}%</p>
            </div>

            <div class="image-row">
                <div class="image-box">
                    <h3>Original</h3>
                    <img src="data:image/png;base64,{b64_original}" alt="Original Image">
                </div>
                <div class="image-box">
                    <h3>Reconstruction</h3>
                    <img src="data:image/png;base64,{b64_recon}" alt="Reconstructed Image">
                </div>
                <div class="image-box">
                    <h3>Anomaly Map</h3>
                    <img src="data:image/png;base64,{b64_mask}" alt="Heatmap">
                </div>
            </div>
        </div>
        <p style="margin-top:20px"><a href="/docs" style="color:#666">Back to Upload</a></p>
    </body>
    </html>
    """

    return HTMLResponse(content=html_content, status_code=200)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)