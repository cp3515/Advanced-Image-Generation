from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import torch
import io
from PIL import Image
import sys
import os

# Add helper_lib to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from helper_lib.model import get_model
from helper_lib.trainer import train_diffusion, train_energy
from helper_lib.generator import generate_samples_diffusion, generate_samples_energy, images_to_grid

# Initialize FastAPI
app = FastAPI(title="Image Generation API", version="2.0.0")

# Global variables
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
models = {}

# Pydantic models for requests
class GenerateRequest(BaseModel):
    model_type: str  # "diffusion" or "energy"
    num_samples: int = 4

class TrainRequest(BaseModel):
    model_type: str  # "diffusion" or "energy"
    num_epochs: int = 5
    batch_size: int = 64
    learning_rate: float = 2e-4


@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    print(f"Starting API on device: {device}")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Image Generation API with Diffusion & Energy Models",
        "endpoints": {
            "generate": "/generate - Generate images",
            "train": "/train - Train models",
            "load_model": "/load_model - Load saved model",
            "health": "/health - Health check"
        },
        "supported_models": ["diffusion", "energy"]
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "device": str(device),
        "loaded_models": list(models.keys())
    }


@app.post("/generate")
async def generate_images(request: GenerateRequest):
    """
    Generate images using diffusion or energy model
    
    Args:
        model_type: "diffusion" or "energy"
        num_samples: number of images to generate
    
    Returns:
        PNG image grid
    """
    try:
        model_type = request.model_type.lower()
        
        # Check if model is loaded
        if model_type not in models:
            # Initialize model if not loaded
            print(f"Initializing {model_type} model...")
            if model_type == "diffusion":
                models[model_type] = get_model("Diffusion", input_channels=3, time_emb_dim=64)
            elif model_type == "energy":
                models[model_type] = get_model("Energy", input_channels=3)
            else:
                raise HTTPException(status_code=400, detail=f"Invalid model_type: {model_type}")
            
            models[model_type] = models[model_type].to(device)
            print(f"{model_type} model initialized")
        
        model = models[model_type]
        model.eval()
        
        # Generate samples
        if model_type == "diffusion":
            samples = generate_samples_diffusion(
                model, 
                device, 
                num_samples=request.num_samples,
                diffusion_steps=1000,
                img_size=(3, 32, 32)
            )
        elif model_type == "energy":
            samples = generate_samples_energy(
                model,
                device,
                num_samples=request.num_samples,
                img_size=(3, 32, 32),
                num_steps=100
            )
        else:
            raise HTTPException(status_code=400, detail="Invalid model_type")
        
        # Convert to image grid
        samples_np = samples.cpu().numpy()
        grid_img_np = images_to_grid(samples_np)
        
        # Convert to PIL Image
        grid_img = Image.fromarray(grid_img_np)
        
        # Convert to bytes
        img_byte_arr = io.BytesIO()
        grid_img.save(img_byte_arr, format='PNG')
        img_byte_arr.seek(0)
        
        return StreamingResponse(img_byte_arr, media_type="image/png")
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/train")
async def train_model(request: TrainRequest):
    """
    Train diffusion or energy model on CIFAR-10
    
    Args:
        model_type: "diffusion" or "energy"
        num_epochs: number of training epochs
        batch_size: batch size
        learning_rate: learning rate
    
    Returns:
        Training status
    """
    try:
        model_type = request.model_type.lower()
        
        # Load CIFAR-10 dataset
        from torchvision import datasets, transforms
        
        transform = transforms.Compose([transforms.ToTensor()])
        
        train_dataset = datasets.CIFAR10(
            root='./data',
            train=True,
            download=True,
            transform=transform
        )
        
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=request.batch_size,
            shuffle=True
        )
        
        # Initialize model
        if model_type == "diffusion":
            model = get_model("Diffusion", input_channels=3, time_emb_dim=64)
        elif model_type == "energy":
            model = get_model("Energy", input_channels=3)
        else:
            raise HTTPException(status_code=400, detail="Invalid model_type")
        
        model = model.to(device)
        
        # Setup optimizer
        optimizer = torch.optim.Adam(model.parameters(), lr=request.learning_rate)
        
        # Train model
        print(f"Starting training for {model_type} model...")
        
        if model_type == "diffusion":
            model = train_diffusion(
                model,
                train_loader,
                optimizer,
                device=device,
                epochs=request.num_epochs
            )
            checkpoint_path = "diffusion_model.pth"
        elif model_type == "energy":
            model = train_energy(
                model,
                train_loader,
                optimizer,
                device=device,
                epochs=request.num_epochs
            )
            checkpoint_path = "energy_model.pth"
        
        # Save model
        torch.save(model.state_dict(), checkpoint_path)
        
        # Store in global models dict
        models[model_type] = model
        
        return {
            "status": "success",
            "message": f"{model_type} model trained for {request.num_epochs} epochs",
            "checkpoint_path": checkpoint_path
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/load_model")
async def load_model(model_type: str, checkpoint_path: str):
    """
    Load a trained model from checkpoint
    
    Args:
        model_type: "diffusion" or "energy"
        checkpoint_path: path to checkpoint file
    """
    try:
        model_type = model_type.lower()
        
        # Initialize model architecture
        if model_type == "diffusion":
            model = get_model("Diffusion", input_channels=3, time_emb_dim=64)
        elif model_type == "energy":
            model = get_model("Energy", input_channels=3)
        else:
            raise HTTPException(status_code=400, detail="Invalid model_type")
        
        # Load checkpoint
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        model = model.to(device)
        
        # Store in global models dict
        models[model_type] = model
        
        return {
            "status": "success",
            "message": f"{model_type} model loaded from {checkpoint_path}"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)