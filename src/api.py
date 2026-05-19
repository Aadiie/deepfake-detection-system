import os
import io
import uuid
import math 
import base64
import torch
import numpy as np
import cv2
import warnings
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from torchvision import transforms
from facenet_pytorch import MTCNN


from model import DeepGuardModel

warnings.filterwarnings("ignore")


app = FastAPI(title="DeepGuard Core API", description="Dual-Stream CNN/FFT Deepfake Detection")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


MODEL_PATH = '../models/deepguard_v6_ready.pth'
IMAGE_SIZE = 256

print("Booting DeepGuard API Server...")
device = torch.device("cpu") 

model = DeepGuardModel().to(device)
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print("  Weights Loaded Successfully.")
else:
    print(f"  ERROR: Model weights not found at {MODEL_PATH}")

mtcnn = MTCNN(image_size=IMAGE_SIZE, margin=40, keep_all=False, device=device)


def generate_fft(pil_image):
    
    gray_image = np.array(pil_image.convert('L'))
    f_transform = np.fft.fft2(gray_image)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
    min_val = np.min(magnitude_spectrum)
    max_val = np.max(magnitude_spectrum)
    magnitude_spectrum = (magnitude_spectrum - min_val) / (max_val - min_val + 1e-8)
    return torch.tensor(magnitude_spectrum, dtype=torch.float32).unsqueeze(0).unsqueeze(0)



@app.get("/")
def read_root():
    return {"status": "DeepGuard API is online and waiting for input."}

@app.post("/predict/image")
async def analyze_image(file: UploadFile = File(...)):
    """
    Receives an image, runs inference + Grad-CAM, and returns JSON.
    """
    temp_filename = f"temp_{uuid.uuid4().hex}.png"
    
    try:
        
        image_bytes = await file.read()
        input_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        
        mtcnn(input_image, save_path=temp_filename)
        
        if not os.path.exists(temp_filename):
            raise HTTPException(status_code=400, detail="No clear face detected in the image.")
            
        face_pil = Image.open(temp_filename).convert('RGB')
        
        spatial_transform = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))])
        color_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        synced_image = spatial_transform(face_pil)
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

        # prediction
        output = model(rgb_tensor, fft_tensor)
        pred_prob = torch.sigmoid(output).item()
        
        model.zero_grad()
        output.backward()
        
        handle_feat.remove()
        handle_grad.remove()
        
        
        pooled_gradients = torch.mean(gradients[0], dim=[0, 2, 3])
        for i in range(features[0].shape[1]):
            features[0][:, i, :, :] *= pooled_gradients[i]
            
        heatmap = torch.mean(features[0], dim=1).squeeze().detach().numpy()
        heatmap = np.maximum(heatmap, 0)
        
        if np.max(heatmap) != 0:
            heatmap /= np.max(heatmap)
            
        
        heatmap_resized = cv2.resize(heatmap, (IMAGE_SIZE, IMAGE_SIZE))
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        original_img_cv = cv2.cvtColor(np.array(synced_image), cv2.COLOR_RGB2BGR)
        superimposed_img = heatmap_colored * 0.4 + original_img_cv * 0.6
        
        
        final_pil = Image.fromarray(cv2.cvtColor(superimposed_img.astype('uint8'), cv2.COLOR_BGR2RGB))
        buffered = io.BytesIO()
        final_pil.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        base64_heatmap = f"data:image/jpeg;base64,{img_str}"
        
        
        verdict = "FAKE" if pred_prob >= 0.5 else "REAL"
        confidence = pred_prob * 100 if pred_prob >= 0.5 else (1 - pred_prob) * 100
        
        return JSONResponse({
            "verdict": verdict,
            "confidence": round(confidence, 2),
            "heatmap": base64_heatmap,
            "message": "Analysis complete."
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
    finally:
        
        if os.path.exists(temp_filename):
            os.remove(temp_filename)


@app.post("/predict/video")
async def analyze_video(file: UploadFile = File(...)):
    """
    Receives an .mp4 video, extracts 1 frame per second using OpenCV, 
    runs the DeepGuard batch analysis, tracks the most anomalous frame,
    and returns the overall verdict alongside a Grad-CAM heatmap.
    """
    video_id = uuid.uuid4().hex
    temp_video_path = f"temp_video_{video_id}.mp4"
    
    try:
        
        with open(temp_video_path, "wb") as buffer:
            buffer.write(await file.read())
            
        
        cap = cv2.VideoCapture(temp_video_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file.")
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if fps == 0 or total_frames == 0:
            raise HTTPException(status_code=400, detail="Video file appears to be empty or corrupted.")
            
        
        frame_skip = math.floor(fps)
        
        frame_count = 0
        extracted_frames = []
        
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_count % frame_skip == 0:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_frame)
                extracted_frames.append(pil_img)
                
            frame_count += 1
            
        cap.release()
        
        if not extracted_frames:
            raise HTTPException(status_code=400, detail="Could not extract any valid frames from the video.")
            
        print(f"Video Processed: Extracted {len(extracted_frames)} frames for DeepGuard analysis.")
        
        
        highest_fake_prob = -1.0
        worst_synced_image = None
        frames_analyzed = 0
        
        spatial_transform = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))])
        color_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        for index, raw_img in enumerate(extracted_frames):
            temp_face_name = f"temp_face_{video_id}_{index}.png"
            
            
            mtcnn(raw_img, save_path=temp_face_name)
            
            if not os.path.exists(temp_face_name):
                continue 
                
            face_pil = Image.open(temp_face_name).convert('RGB')
            synced_image = spatial_transform(face_pil)
            rgb_tensor = color_transform(synced_image).unsqueeze(0).to(device)
            fft_tensor = generate_fft(synced_image).to(device)
            
            with torch.no_grad(): 
                output = model(rgb_tensor, fft_tensor)
                prob = torch.sigmoid(output).item()
                
            
            if prob > highest_fake_prob:
                highest_fake_prob = prob
                worst_synced_image = synced_image
                
            frames_analyzed += 1
            os.remove(temp_face_name) 
            
        if frames_analyzed == 0:
            raise HTTPException(status_code=400, detail="Could not detect a clear face in any of the extracted video frames.")

        # Generating Grad-CAM for the Worst Frame 
        base64_heatmap = None
        if worst_synced_image is not None:
            rgb_tensor = color_transform(worst_synced_image).unsqueeze(0).requires_grad_(True).to(device)
            fft_tensor = generate_fft(worst_synced_image).to(device)
            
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
            model.zero_grad()
            output.backward()
            
            handle_feat.remove()
            handle_grad.remove()
            
            pooled_gradients = torch.mean(gradients[0], dim=[0, 2, 3])
            for i in range(features[0].shape[1]):
                features[0][:, i, :, :] *= pooled_gradients[i]
                
            heatmap = torch.mean(features[0], dim=1).squeeze().cpu().detach().numpy()
            heatmap = np.maximum(heatmap, 0)
            if np.max(heatmap) != 0: 
                heatmap /= np.max(heatmap)
                
            heatmap_resized = cv2.resize(heatmap, (IMAGE_SIZE, IMAGE_SIZE))
            heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
            original_img_cv = cv2.cvtColor(np.array(worst_synced_image), cv2.COLOR_RGB2BGR)
            superimposed_img = heatmap_colored * 0.4 + original_img_cv * 0.6
            
            final_pil = Image.fromarray(cv2.cvtColor(superimposed_img.astype('uint8'), cv2.COLOR_BGR2RGB))
            buffered = io.BytesIO()
            final_pil.save(buffered, format="JPEG")
            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            base64_heatmap = f"data:image/jpeg;base64,{img_str}"
        
        
        verdict = "FAKE" if highest_fake_prob >= 0.5 else "REAL"
        confidence = highest_fake_prob * 100 if highest_fake_prob >= 0.5 else (1 - highest_fake_prob) * 100
        
        return JSONResponse({
            "verdict": verdict,
            "confidence": round(confidence, 2),
            "frames_analyzed": frames_analyzed,
            "heatmap": base64_heatmap,
            "message": "Video analysis complete."
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
    finally:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)