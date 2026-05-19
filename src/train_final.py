import os
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

from model import DeepGuardModel


DATA_DIR = '../data/processed/vaccine' 
EXISTING_MODEL_PATH = '../models/deepguard_ultimate.pth'
VACCINE_MODEL_SAVE_PATH = '../models/deepguard_v6_ready.pth'

BATCH_SIZE = 16
EPOCHS = 10         
LEARNING_RATE = 1e-5 

class VaccineDataset(Dataset):
    def __init__(self, data_dir, image_size=256):
        self.data = []
        self.labels = []
        self.image_size = image_size
        
        real_dir = os.path.join(data_dir, 'real')
        fake_dir = os.path.join(data_dir, 'fake')
        valid_extensions = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
        
        if os.path.exists(real_dir):
            for f in os.listdir(real_dir):
                if f.endswith(valid_extensions):
                    self.data.append(os.path.join(real_dir, f))
                    self.labels.append(0)
                    
        if os.path.exists(fake_dir):
            for f in os.listdir(fake_dir):
                if f.endswith(valid_extensions):
                    self.data.append(os.path.join(fake_dir, f))
                    self.labels.append(1)
                    
        print(f" Vaccine Dataset Loaded: {self.labels.count(0)} Real | {self.labels.count(1)} Fake")

    def __len__(self):
        return len(self.data)

    def generate_fft(self, pil_image):
        gray_image = np.array(pil_image.convert('L'))
        f_transform = np.fft.fft2(gray_image)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
        min_val = np.min(magnitude_spectrum)
        max_val = np.max(magnitude_spectrum)
        magnitude_spectrum = (magnitude_spectrum - min_val) / (max_val - min_val + 1e-8)
        return torch.tensor(magnitude_spectrum, dtype=torch.float32).unsqueeze(0)

    def __getitem__(self, idx):
        img_path = self.data[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.float32)

        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            image = Image.new('RGB', (self.image_size, self.image_size))

        spatial_transform = transforms.Resize((self.image_size, self.image_size))
        color_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        synced_image = spatial_transform(image)
        rgb_tensor = color_transform(synced_image)
        fft_tensor = self.generate_fft(synced_image)

        return rgb_tensor, fft_tensor, label


def main():
    
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(os.path.dirname(VACCINE_MODEL_SAVE_PATH), exist_ok=True)

    if not os.path.exists(EXISTING_MODEL_PATH):
        print(f" ERROR: Cannot find {EXISTING_MODEL_PATH}. Check file path.")
        return

    print("\n Loading the SOTA Vaccine Dataset...")
    full_dataset = VaccineDataset(data_dir=DATA_DIR)
    
    if len(full_dataset) == 0:
        print(" ERROR: Still found 0 images. Check your folder paths.")
        return
    
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = DeepGuardModel().to(device)
    print(f"Injecting baseline weights from {EXISTING_MODEL_PATH}...")
    model.load_state_dict(torch.load(EXISTING_MODEL_PATH, map_location=device))

    
    for param in model.rgb_stream.parameters():
        param.requires_grad = False 
    for param in model.fft_stream.parameters():
        param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True

    criterion = nn.BCEWithLogitsLoss() 
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE, weight_decay=1e-5)

    print("\n Starting Training...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss, correct_preds, total_preds = 0.0, 0, 0

        for rgb_imgs, fft_imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
            rgb_imgs, fft_imgs, labels = rgb_imgs.to(device), fft_imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(rgb_imgs, fft_imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            predictions = (torch.sigmoid(outputs) >= 0.5).float()
            correct_preds += (predictions == labels).sum().item()
            total_preds += labels.size(0)

        train_acc = correct_preds / total_preds
        train_loss = running_loss / len(train_loader)

       
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for rgb_imgs, fft_imgs, labels in val_loader:
                rgb_imgs, fft_imgs, labels = rgb_imgs.to(device), fft_imgs.to(device), labels.to(device)
                outputs = model(rgb_imgs, fft_imgs)
                predictions = (torch.sigmoid(outputs) >= 0.5).float()
                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total
        print(f"Epoch {epoch+1}: Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}%")

        
        torch.save(model.state_dict(), VACCINE_MODEL_SAVE_PATH)
        print(f"Saved: {VACCINE_MODEL_SAVE_PATH}\n")

if __name__ == '__main__':
    main()