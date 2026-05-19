import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm


from dataset import DeepGuardDataset
from model import DeepGuardModel


DATA_DIR = '../data/processed/train_ff++'
MODEL_SAVE_PATH = '../models/deepguard_best.pth'
BATCH_SIZE = 32  
EPOCHS = 10      
LEARNING_RATE = 0.0001

def main():
    
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(" Apple Silicon (MPS) detected! Training on GPU.")
    else:
        device = torch.device("cpu")
        print("MPS not found. Training on CPU.")

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

   
    print("\nLoading dataset...")
    full_dataset = DeepGuardDataset(data_dir=DATA_DIR)
    
   
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    print(f" Data Split: {train_size} Training Images | {val_size} Validation Images")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

   
    model = DeepGuardModel().to(device)
    
    
    criterion = nn.BCEWithLogitsLoss() 
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)

    best_val_loss = float('inf')

   
    print("\n🔥 Starting Training Loop...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct_preds = 0
        total_preds = 0

        
        for rgb_imgs, fft_imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
            
            rgb_imgs = rgb_imgs.to(device)
            fft_imgs = fft_imgs.to(device)
            labels = labels.to(device)

           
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
                rgb_imgs = rgb_imgs.to(device)
                fft_imgs = fft_imgs.to(device)
                labels = labels.to(device)
                
                outputs = model(rgb_imgs, fft_imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                predictions = (torch.sigmoid(outputs) >= 0.5).float()
                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total
        val_loss = val_loss / len(val_loader)

        print(f" Epoch {epoch+1} Results: Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")

        # Saving the Best Model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f" New best model saved to {MODEL_SAVE_PATH}\n")

if __name__ == '__main__':
    main()