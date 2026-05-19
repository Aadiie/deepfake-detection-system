import os
import torch
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms
from facenet_pytorch import MTCNN
from model import DeepGuardModel

MODEL_PATH = '../models/deepguard_v6_ready.pth'
IMAGE_SIZE = 256

def generate_fft(pil_image):
    """Generates the frequency map for the dual-stream architecture."""
    gray_image = np.array(pil_image.convert('L'))
    f_transform = np.fft.fft2(gray_image)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
    
    min_val = np.min(magnitude_spectrum)
    max_val = np.max(magnitude_spectrum)
    magnitude_spectrum = (magnitude_spectrum - min_val) / (max_val - min_val + 1e-8)
    
    return torch.tensor(magnitude_spectrum, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

def generate_heatmap(image_path):
    
    image_path = image_path.replace('\\ ', ' ').strip().strip("'").strip('"')
    
    if not os.path.exists(image_path):
        print(f" Error: Cannot find image at path: {image_path}")
        return

    
    device = torch.device("cpu") 

    print("🔍 Scanning image for faces...")
    mtcnn = MTCNN(image_size=IMAGE_SIZE, margin=40, keep_all=False, device=device)
    
    try:
        raw_image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f" Error loading image: {e}")
        return
    
    temp_face_path = "temp_heatmap_face.png"
    face = mtcnn(raw_image, save_path=temp_face_path)

    if face is None or not os.path.exists(temp_face_path):
        print(" Error: No clear face detected in this image. DeepGuard requires a face.")
        return

    
    model = DeepGuardModel().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print("Vaccine Model loaded. Generating diagnostic heatmap...")

   
    image = Image.open(temp_face_path).convert('RGB')
    spatial_transform = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))])
    color_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    synced_image = spatial_transform(image)
    
    
    rgb_tensor = color_transform(synced_image).unsqueeze(0).requires_grad_(True)
    fft_tensor = generate_fft(synced_image)

    
    target_layer = model.rgb_stream.features[-1]
    
    features = []
    gradients = []

    def save_features(module, input, output):
        features.append(output)
    def save_gradients(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    handle_feat = target_layer.register_forward_hook(save_features)
    handle_grad = target_layer.register_full_backward_hook(save_gradients)

   
    output = model(rgb_tensor, fft_tensor)
    pred_prob = torch.sigmoid(output).item()
    
    
    model.zero_grad()
    output.backward()

    
    handle_feat.remove()
    handle_grad.remove()

    # Generating Heatmap Math
    pooled_gradients = torch.mean(gradients[0], dim=[0, 2, 3])
    for i in range(features[0].shape[1]):
        features[0][:, i, :, :] *= pooled_gradients[i]
        
    heatmap = torch.mean(features[0], dim=1).squeeze().detach().numpy()
    heatmap = np.maximum(heatmap, 0)
    
    
    if np.max(heatmap) == 0:
        print(" Warning: Heatmap gradients are zero. Model might be highly uncertain.")
    else:
        heatmap /= np.max(heatmap) 

    
    heatmap_resized = cv2.resize(heatmap, (IMAGE_SIZE, IMAGE_SIZE))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    
    original_img_cv = cv2.cvtColor(np.array(synced_image), cv2.COLOR_RGB2BGR)
    superimposed_img = heatmap_colored * 0.4 + original_img_cv * 0.6
    
    output_filename = 'heatmap_result.jpg'
    cv2.imwrite(output_filename, superimposed_img)
    
    
    if os.path.exists(temp_face_path):
        os.remove(temp_face_path)
    
    print("-" * 30)
    print(f" Diagnostic Heatmap saved successfully as '{output_filename}' in your src/ folder.")
    
    if pred_prob >= 0.5:
        confidence = pred_prob * 100
        print(f" VERDICT: FAKE DETECTED (Confidence: {confidence:.2f}%)")
    else:
        confidence = (1 - pred_prob) * 100
        print(f" VERDICT: AUTHENTIC (Confidence: {confidence:.2f}%)")
    print("-" * 30)

if __name__ == '__main__':
    print("=== DeepGuard XAI (Explainable AI) Engine ===")
    test_img = input("Drag & Drop an image here to generate its Heatmap: ")
    generate_heatmap(test_img)