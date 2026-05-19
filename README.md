# DeepGuard: AI-Driven Deepfake Image Detection System

DeepGuard is an AI-powered deepfake image detection system that combines Convolutional Neural Networks (CNNs), Fast Fourier Transform (FFT), and Explainable AI techniques to detect manipulated and synthetic facial images with high accuracy.

---

## Overview

With the rapid advancement of Generative AI, deepfake images have become increasingly realistic and difficult to identify manually. DeepGuard addresses this challenge using a hybrid dual-stream architecture that analyzes both:

- Spatial visual features
- Frequency-domain forensic artifacts

The system integrates deep learning, image forensics, and explainable AI to provide robust and interpretable deepfake detection.

---

## Key Features

- Deepfake image classification (Real vs Fake)
- Dual-stream CNN + FFT architecture
- Frequency-domain forensic analysis
- Explainable AI using Grad-CAM
- Real-time inference pipeline
- Confidence score generation
- React-based modern UI
- FastAPI backend integration
- Scalable and modular architecture

---

# Tech Stack

## Frontend
- React
- TypeScript
- Tailwind CSS
- Vite

## Backend
- Python
- FastAPI
- Uvicorn

## Deep Learning & AI
- PyTorch
- EfficientNet
- CNN
- FFT (Fast Fourier Transform)
- Grad-CAM

## Libraries
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn
- tqdm

## Development Tools
- VS Code
- Git & GitHub
- Jupyter Notebook

---

# System Architecture

```text
Input Image
      ↓
Preprocessing & Face Extraction
      ↓
 ┌─────────────────────┐
 │ Dual Stream System  │
 └─────────────────────┘
      ↓                ↓
Spatial Features     Frequency Features
(CNN/EfficientNet)   (FFT Analysis)
      ↓                ↓
      └──── Feature Fusion ────┘
                    ↓
          Classification Layer
                    ↓
         Real / Fake Prediction
                    ↓
        Grad-CAM Explainability
```

---

# Deep Learning Methodology

## Spatial Stream
The spatial stream uses EfficientNet-based CNN architecture to extract:

- textures
- edges
- lighting inconsistencies
- facial manipulation artifacts

## Frequency Stream
The frequency stream applies Fast Fourier Transform (FFT) to detect:

- hidden spectral artifacts
- synthetic noise signatures
- frequency inconsistencies introduced during image generation

## Feature Fusion
Both spatial and frequency features are fused together to improve:

- robustness
- generalization
- detection accuracy

---

# Dataset Used

The system was trained and evaluated using publicly available deepfake datasets:

- FaceForensics++
- DFDC (Deepfake Detection Challenge)
- Celeb-DF

The datasets include:
- real facial images
- GAN-generated images
- manipulated deepfake media
- synthetic facial content

---

# Performance Highlights

The DeepGuard architecture demonstrated strong performance in:

- deepfake detection accuracy
- cross-dataset generalization
- robustness against advanced generative models
- frequency artifact detection

The hybrid CNN + FFT approach significantly improved detection capability compared to traditional single-stream CNN models.

---

# Explainable AI (XAI)

DeepGuard integrates Grad-CAM visualization to improve transparency and interpretability.

The system highlights:
- manipulated facial regions
- suspicious image areas
- regions contributing most to prediction

This improves:
- forensic analysis
- model transparency
- trustworthiness of predictions

---

# Project Structure

```text
deepfake-detection-system/
│
├── api/
├── data/
├── frontend/
├── models/
├── notebooks/
├── results/
├── src/
│
├── training_logs.txt
├── README.md
└── .gitignore
```

---

# Installation & Setup

## Clone Repository

```bash
git clone https://github.com/Aadiie/deepfake-detection-system.git
```

---

# Backend Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Run backend server:

```bash
uvicorn api:app --reload
```

---

# Frontend Setup

Navigate to frontend folder:

```bash
cd frontend
```

Install frontend dependencies:

```bash
npm install
```

Run frontend server:

```bash
npm run dev
```

---

# Model Training

Run training script:

```bash
python src/train.py
```

Additional experimental training scripts:

```bash
python src/train_v2.py
python src/train_phase3.py
python src/train_final.py
```

---

# Results

The DeepGuard system successfully identified synthetic image artifacts using combined spatial and frequency-domain analysis.

The architecture improved:
- detection robustness
- feature representation quality
- forensic interpretability
- real-world applicability

---

# Screenshots



## Prediction Result

<img width="955" height="384" alt="image" src="https://github.com/user-attachments/assets/d4c1365d-d308-4203-9660-ba56b1c4f33c" />


## Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

## ROC Curve

![ROC Curve](results/roc_curve.png)

## Performance Metrics

![Performance Metrics](results/metrics_barchart.png)

---

# Future Improvements

- Real-time video deepfake detection
- Audio deepfake detection
- Transformer-based architectures
- Cloud deployment
- Mobile application support
- Multimodal forensic analysis
- Distributed inference pipeline

---

# Applications

DeepGuard can be used in:

- Digital Forensics
- Cybersecurity
- Journalism & Media Verification
- Social Media Moderation
- Fraud Prevention
- Identity Verification
- Law Enforcement

---

# Research Contributions

This project contributes to:

- Hybrid deepfake detection methodologies
- Spatial-frequency forensic analysis
- Explainable AI for multimedia forensics
- Robust cross-dataset deepfake detection
- Deployable AI forensic systems

---

# Author

## Aditya Dhamala

Bachelor of Technology  
Computer Science and Engineering (Data Science)  
Vellore Institute of Technology (VIT)

---

# Supervisor

Prof. Saravanaguru RA K  
School of Computer Science and Engineering  
Vellore Institute of Technology (VIT)

---

# License

This project is intended for academic and research purposes only.

---

# References

- FaceForensics++
- DFDC Dataset
- Celeb-DF
- EfficientNet
- PyTorch
- Fast Fourier Transform (FFT)
- Grad-CAM
