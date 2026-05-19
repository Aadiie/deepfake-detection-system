import torch
import torch.nn as nn
import torchvision.models as models

class FFT_Stream(nn.Module):
    def __init__(self):
        super(FFT_Stream, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)) 
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1) 
        return x

class DeepGuardModel(nn.Module):
    def __init__(self):
        super(DeepGuardModel, self).__init__()
        
        # Stream 1: Spatial (RGB) - EfficientNet-B0
        # Outputs 1280 features
        self.rgb_stream = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.rgb_stream.classifier = nn.Identity() 

        # Stream 2: Frequency (FFT)
        # Outputs 64 features
        self.fft_stream = FFT_Stream() 

        
      
        self.classifier = nn.Sequential(
            
            nn.Linear(in_features=1280 + 64, out_features=512),
            nn.BatchNorm1d(512), 
            nn.ReLU(),
            nn.Dropout(p=0.5),   
            
            nn.Linear(in_features=512, out_features=128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            
            nn.Linear(in_features=128, out_features=1)
        )

    def forward(self, rgb_data, fft_data):
        # rgb extraction
        rgb_features = self.rgb_stream(rgb_data)
        
        #  Extract FFT features
        fft_features = self.fft_stream(fft_data)
        
        # 3. Fuse them together
        fused_features = torch.cat((rgb_features, fft_features), dim=1)
        
        # 4. Final classification
        output = self.classifier(fused_features)
        
        return output.squeeze(1)

if __name__ == '__main__':
    print("Initializing Upgraded DeepGuard Dual-Stream Model...")
    dummy_rgb = torch.randn(16, 3, 256, 256)
    dummy_fft = torch.randn(16, 1, 256, 256)
    model = DeepGuardModel()
    predictions = model(dummy_rgb, dummy_fft)
    
    print("\n Multi-layer Architecture working!")
    print(f"Fused Feature Map: 1344 features")
    print(f"Output Shape: {predictions.shape}")