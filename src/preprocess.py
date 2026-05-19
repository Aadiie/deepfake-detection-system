import os
import cv2
import torch
from PIL import Image
from tqdm import tqdm
from facenet_pytorch import MTCNN


INPUT_DIR = '../data/raw/FaceForensics++_C23'
OUTPUT_DIR = '../data/processed/train_ff++'
FRAME_SKIP = 30  
IMAGE_SIZE = 256 


device = torch.device('cpu')
print(" Using CPU for MTCNN to ensure stable face extraction.")


mtcnn = MTCNN(
    image_size=IMAGE_SIZE, 
    margin=40, 
    keep_all=False, 
    select_largest=True, 
    post_process=False, 
    device=device
)

def process_video(video_path, output_folder, video_name):
    """Extracts frames from a video, detects the face, and saves the cropped image."""
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % FRAME_SKIP == 0:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)

            save_path = os.path.join(output_folder, f"{video_name}_frame_{frame_count:04d}.png")

            try:
                
                face = mtcnn(pil_image, save_path=save_path)
                
               
                if face is not None and os.path.exists(save_path):
                    saved_count += 1
            except Exception as e:
                pass 

        frame_count += 1

    cap.release()
    return saved_count

def main():
    real_out_dir = os.path.join(OUTPUT_DIR, 'real')
    fake_out_dir = os.path.join(OUTPUT_DIR, 'fake')
    os.makedirs(real_out_dir, exist_ok=True)
    os.makedirs(fake_out_dir, exist_ok=True)

    categories = ['original', 'Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']

    for category in categories:
        category_path = os.path.join(INPUT_DIR, category)
        
        if not os.path.exists(category_path):
            continue

        target_out_dir = real_out_dir if category == 'original' else fake_out_dir
        video_files = [f for f in os.listdir(category_path) if f.endswith('.mp4')]
        
        print(f"\nProcessing {len(video_files)} videos in '{category}'...")

        total_saved_this_category = 0

        for video_file in tqdm(video_files, desc=f"Extracting {category}"):
            video_path = os.path.join(category_path, video_file)
            video_name = os.path.splitext(video_file)[0]
            prefix_name = f"{category}_{video_name}"
            
            
            saved = process_video(video_path, target_out_dir, prefix_name)
            total_saved_this_category += saved
            
        print(f"Successfully saved {total_saved_this_category} face images for {category}!")

    print("\nAll Preprocessing Complete!")

if __name__ == '__main__':
    main()