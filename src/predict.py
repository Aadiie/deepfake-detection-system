import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from facenet_pytorch import MTCNN
from model import DeepGuardModel


MODEL_PATH = '../models/deepguard_v6_ready.pth'
IMAGE_SIZE = 256

def generate_fft(pil_image):
    """Exact same FFT math used during training to prevent domain shift."""
    gray_image = np.array(pil_image.convert('L'))
    f_transform = np.fft.fft2(gray_image)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
    
    min_val = np.min(magnitude_spectrum)
    max_val = np.max(magnitude_spectrum)
    magnitude_spectrum = (magnitude_spectrum - min_val) / (max_val - min_val + 1e-8)
    
    return torch.tensor(magnitude_spectrum, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

def predict_image(image_path):
    image_path = image_path.replace('\\ ', ' ').strip().strip("'").strip('"')

    if not os.path.exists(image_path):
        print(f" Error: Cannot find image at path: {image_path}")
        return

    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cpu_device = torch.device("cpu")
    
    print("Scanning image for faces...")
    
    mtcnn = MTCNN(
        image_size=IMAGE_SIZE, 
        margin=40, 
        keep_all=False, 
        select_largest=True, 
        post_process=False, 
        device=cpu_device 
    )
    
    try:
        raw_image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    temp_face_path = "temp_inference_face.png"
    
    
    face = mtcnn(raw_image, save_path=temp_face_path)

    if face is None or not os.path.exists(temp_face_path):
        print(" Error: No clear face detected in this image. DeepGuard requires a face.")
        return
        
    print(" Face isolated. Running DeepGuard analysis...")

   
    model = DeepGuardModel().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval() 

    
    image = Image.open(temp_face_path).convert('RGB')

    spatial_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    ])
    
    color_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) 
    ])

    synced_image = spatial_transform(image)
    rgb_tensor = color_transform(synced_image).unsqueeze(0).to(device)
    fft_tensor = generate_fft(synced_image).to(device)

    
    with torch.no_grad():
        output = model(rgb_tensor, fft_tensor)
        probability = torch.sigmoid(output).item()

    
    if os.path.exists(temp_face_path):
        os.remove(temp_face_path)

  
    print("-" * 30)
    if probability >= 0.5:
        confidence = probability * 100
        print(f" VERDICT: FAKE DETECTED")
        print(f"   Confidence: {confidence:.2f}%")
    else:
        confidence = (1 - probability) * 100
        print(f"VERDICT: AUTHENTIC (REAL)")
        print(f"   Confidence: {confidence:.2f}%")
    print("-" * 30)


    # 5. The Verdict (Ablation Testing)
    with torch.no_grad():
        # 1. Full Hybrid Output (Normal)
        output_hybrid = model(rgb_tensor, fft_tensor)
        prob_hybrid = torch.sigmoid(output_hybrid).item()

        # 2. Spatial Stream ONLY (Blind the FFT)
        blank_fft = torch.zeros_like(fft_tensor).to(device)
        output_spatial = model(rgb_tensor, blank_fft)
        prob_spatial = torch.sigmoid(output_spatial).item()

        # 3. Spectral Stream ONLY (Blind the RGB)
        blank_rgb = torch.zeros_like(rgb_tensor).to(device)
        output_spectral = model(blank_rgb, fft_tensor)
        prob_spectral = torch.sigmoid(output_spectral).item()

    # Print the breakdown
    print(f"Combined Hybrid Confidence: {prob_hybrid * 100:.2f}%")
    print(f"Spatial (CNN) Confidence Only: {prob_spatial * 100:.2f}%")
    print(f"Spectral (FFT) Confidence Only: {prob_spectral * 100:.2f}%")

if __name__ == '__main__':
    print("=== DeepGuard Inference Engine ===")
    test_img = input("Drag & Drop an image here to test: ")
    predict_image(test_img)






