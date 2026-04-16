import os
import io
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from efficientnet_pytorch import EfficientNet
import uvicorn
from fastapi.responses import FileResponse 
from fastapi import FastAPI, UploadFile, File


app = FastAPI(
    title="Skin Lesion Classification API",
    description="Upload a skin lesion image to get its classification.",
)


device = "mps" if torch.backends.mps.is_available() else \
         "cuda" if torch.cuda.is_available() else "cpu"
model_path = "checkpoints/fusion_final.pth"
image_size = 128
latent_dim = 64  # must match training


CLASS_TO_IDX = {
    'bkl': 0,
    'nv': 1,
    'df': 2,
    'mel': 3,
    'vasc': 4,
    'bcc': 5,
    'akiec': 6
}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}

print(f"Using device: {device}")
print(f"Loading model from: {model_path}")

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

        self.classifier = nn.Linear(latent_dim, 7) # 7 classes

    def encode(self, x):
        feats = self.encoder(x)
        mu = self.fc_mu(feats)
        logvar = self.fc_logvar(feats)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        # Use mu directly during inference (as in your test script)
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
        # Return only what's needed for inference
        return recon, class_out


api_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),

])


model = FusionModel(latent_dim).to(device)
try:
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()  # Set model to evaluation mode
    print("✅ Model Loaded Successfully")
except FileNotFoundError:
    print(f"❌ Error: Model file not found at {model_path}")
    model = None # Set model to None to handle error in endpoint
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None


@app.post("/classify/")
async def classify_image(file: UploadFile = File(...)):
    """
    Accepts an image file, processes it, and returns the classification.
    """
    if model is None:
        return {"error": "Model not loaded. Check server logs."}, 500

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        return {"error": "Invalid image file."}, 400

 
    image_tensor = api_transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(device)  # Add batch dim

    with torch.no_grad():
        _, class_out = model(image_tensor)
        
        probabilities = torch.nn.functional.softmax(class_out, dim=1)
        confidence = torch.max(probabilities).item()
        pred_idx = torch.argmax(probabilities, dim=1).item()

    class_name = IDX_TO_CLASS.get(pred_idx, "Unknown")
    
    return {
        "class_name": class_name,
        "class_id": pred_idx,
        "confidence": f"{confidence:.4f}"
    }
    

if __name__ == "__main__":
    print("Starting API server...")
    uvicorn.run(app, host="127.0.0.1", port=8000)