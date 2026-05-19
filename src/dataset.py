import os
import random
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class DeepGuardDataset(Dataset):
    def __init__(self, data_dir, image_size=256, balance_data=True):
        self.data_dir = data_dir
        self.image_size = image_size
        
        self.real_dir = os.path.join(data_dir, 'real')
        self.fake_dir = os.path.join(data_dir, 'fake')
        
        real_paths = [os.path.join(self.real_dir, f) for f in os.listdir(self.real_dir) if f.endswith('.png')]
        fake_paths = [os.path.join(self.fake_dir, f) for f in os.listdir(self.fake_dir) if f.endswith('.png')]
        
        if balance_data:
            min_count = min(len(real_paths), len(fake_paths))
            random.shuffle(real_paths)
            random.shuffle(fake_paths)
            self.real_paths = real_paths[:min_count]
            self.fake_paths = fake_paths[:min_count]
            print(f"⚖️ Dataset balanced: {min_count} Real | {min_count} Fake")
        else:
            self.real_paths = real_paths
            self.fake_paths = fake_paths

        self.all_paths = self.real_paths + self.fake_paths
        self.labels = [0] * len(self.real_paths) + [1] * len(self.fake_paths)
        
       
       
        self.spatial_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.RandomHorizontalFlip(p=0.5) 
        ])
        
        
        self.color_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) 
        ])

    def generate_fft(self, pil_image):
        gray_image = np.array(pil_image.convert('L'))
        f_transform = np.fft.fft2(gray_image)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
        
       
        min_val = np.min(magnitude_spectrum)
        max_val = np.max(magnitude_spectrum)
        magnitude_spectrum = (magnitude_spectrum - min_val) / (max_val - min_val + 1e-8)
        
        fft_tensor = torch.tensor(magnitude_spectrum, dtype=torch.float32).unsqueeze(0)
        return fft_tensor

    def __len__(self):
        return len(self.all_paths)

    def __getitem__(self, idx):
        img_path = self.all_paths[idx]
        label = self.labels[idx]
        
        image = Image.open(img_path).convert('RGB')
        
       
        synced_image = self.spatial_transform(image)
        
        
        rgb_tensor = self.color_transform(synced_image)
        
        
        fft_tensor = self.generate_fft(synced_image)
        
        return rgb_tensor, fft_tensor, torch.tensor(label, dtype=torch.float32)

if __name__ == '__main__':
    print("Testing DeepGuard Data Loader...")
    test_dataset = DeepGuardDataset(data_dir='../data/processed/train_ff++')
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=True)
    rgb_batch, fft_batch, label_batch = next(iter(test_loader))
    
    print("\n Data Loader is working perfectly!")
    print(f"RGB Batch Shape: {rgb_batch.shape}")
    print(f"FFT Batch Shape: {fft_batch.shape}")
    print(f"Labels Batch:    {label_batch.shape}")