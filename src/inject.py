import os
import random
import shutil
from tqdm import tqdm

def inject_images(source_folder, destination_folder, amount=3000):
    print(f"\nTarget: Copying {amount} images")
    print(f"From: {source_folder}")
    print(f"To:   {destination_folder}")
    
    
    if not os.path.exists(source_folder):
        print(f"Error: Source folder not found: {source_folder}")
        return
        
    if not os.path.exists(destination_folder):
        print(f" Error: Destination folder not found: {destination_folder}")
        return

    
    valid_extensions = ('.png', '.jpg', '.jpeg')
    all_files = [f for f in os.listdir(source_folder) if f.lower().endswith(valid_extensions)]
    
    if len(all_files) == 0:
        print(" Error: No images found in the source folder.")
        return
        
    actual_amount = min(amount, len(all_files))
    
    
    selected_files = random.sample(all_files, actual_amount)
    
    
    for filename in tqdm(selected_files, desc=f"Copying to {os.path.basename(destination_folder)}"):
        src_path = os.path.join(source_folder, filename)
        dest_path = os.path.join(destination_folder, filename)
        
       
        if os.path.exists(dest_path):
            dest_path = os.path.join(destination_folder, f"injected_{filename}")
            
        
        shutil.copy2(src_path, dest_path)
        
    print(f"Successfully injected {actual_amount} images into {destination_folder}!")

if __name__ == '__main__':
    print("=== DeepGuard Automated Data Injector ===")
    
    
    SOURCE_FAKE = "/Users/aditya/Documents/VIT/8thSem/Capstone/Deep_Guard/data/realvsfake162k_bywish/RealVsFake/RealVsFake/Fake"
    SOURCE_REAL = "/Users/aditya/Documents/VIT/8thSem/Capstone/Deep_Guard/data/realvsfake162k_bywish/RealVsFake/RealVsFake/Real"
    
    DEST_FAKE = "/Users/aditya/Documents/VIT/8thSem/Capstone/Deep_Guard/data/processed/train_FF++/fake"
    DEST_REAL = "/Users/aditya/Documents/VIT/8thSem/Capstone/Deep_Guard/data/processed/train_FF++/real"
    
    print("\n--- INJECTING FAKE (STABLE DIFFUSION) IMAGES ---")
    inject_images(SOURCE_FAKE, DEST_FAKE, amount=3000)
    
    print("\n--- INJECTING REAL (FFHQ/CelebA) IMAGES ---")
    inject_images(SOURCE_REAL, DEST_REAL, amount=3000)
    
    print("\n All data injected safely. You are cleared to run train_v2.py.")