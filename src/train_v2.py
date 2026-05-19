import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from dataset import DeepGuardDataset
from model import DeepGuardModel


DATA_DIR = '../data/processed/train_ff++'
NEW_MODEL_SAVE_PATH = '../models/deepguard_final_master.pth'

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-4

def main():
    
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(" Apple Silicon (MPS) detected! Training on GPU.")
    else:
        device = torch.device("cpu")
        print(" MPS not found. Training on CPU.")

    os.makedirs(os.path.dirname(NEW_MODEL_SAVE_PATH), exist_ok=True)

    
    print("\n Loading the Master Dataset (FF++ + Diffusion Mix)...")
    try:
        full_dataset = DeepGuardDataset(data_dir=DATA_DIR)
    except Exception as e:
        print(f" Error loading dataset: {e}")
        return
    
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    print(f" Total Images: {len(full_dataset)} | Training: {train_size} | Validation: {val_size}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    
    model = DeepGuardModel().to(device)
    print(" Model initialized with the new Fusion Head architecture.")

    
    print(" Freezing EfficientNet backbone, training the Fusion Head and FFT stream...")
    for name, param in model.rgb_stream.named_parameters():
        param.requires_grad = False 

   
    criterion = nn.BCEWithLogitsLoss() 
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    best_val_acc = 0.0

    
    print("\n Starting Master Training (Phase 6 Final)...")
    for epoch in range(EPOCHS):
        model.train()
        model.rgb_stream.eval() 

        running_loss = 0.0
        correct_preds = 0
        total_preds = 0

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
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for rgb_imgs, fft_imgs, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]"):
                rgb_imgs, fft_imgs, labels = rgb_imgs.to(device), fft_imgs.to(device), labels.to(device)
                
                outputs = model(rgb_imgs, fft_imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                predictions = (torch.sigmoid(outputs) >= 0.5).float()
                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total
        val_loss = val_loss / len(val_loader)
        scheduler.step() 

        print(f"Epoch {epoch+1}: Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | LR: {optimizer.param_groups[0]['lr']}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), NEW_MODEL_SAVE_PATH)
            print(f"Best Master Model saved with {val_acc*100:.2f}% Acc!\n")

if __name__ == '__main__':
    main()