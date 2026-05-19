import os
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report, accuracy_score
from torch.utils.data import DataLoader
from dataset import DeepGuardDataset
from model import DeepGuardModel


os.makedirs('../results', exist_ok=True)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = DeepGuardModel().to(device)
model.load_state_dict(torch.load('../models/deepguard_v6_ready.pth', map_location=device))
model.eval()

test_dataset = DeepGuardDataset(data_dir='../data/processed/train_ff++', balance_data=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

all_labels = []
all_probs = []

print(" Running evaluation for graph generation...")
with torch.no_grad():
    for rgb, fft, labels in test_loader:
        outputs = model(rgb.to(device), fft.to(device))
        probs = torch.sigmoid(outputs).cpu().numpy()
        all_labels.extend(labels.numpy())
        all_probs.extend(probs)

# confusion matrix 
binary_preds = [1 if p >= 0.5 else 0 for p in all_probs]
cm = confusion_matrix(all_labels, binary_preds)

plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', 
            xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('DeepGuard Dual-Stream Confusion Matrix')
plt.savefig('../results/confusion_matrix.png')
print(" Saved: confusion_matrix.png")

## roc - auc curve 
fpr, tpr, _ = roc_curve(all_labels, all_probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")
plt.savefig('../results/roc_curve.png')
print(" Saved: roc_curve.png")

# calculating exact metrics 
print("\n" + "="*40)
print(" DeepGuard Performance Metrics ")
print("="*40)
acc = accuracy_score(all_labels, binary_preds)
print(f"Accuracy:  {acc * 100:.2f}%")

report = classification_report(all_labels, binary_preds, target_names=['Real (0)', 'Fake (1)'])
print("\nDetailed Report:")
print(report)
print("="*40)

# generate metrics bar chart 
print(" Generating Performance Metrics Bar Chart...")
report_dict = classification_report(all_labels, binary_preds, target_names=['Real (0)', 'Fake (1)'], output_dict=True)

metrics_data = {
    'Metric': ['Precision', 'Recall', 'F1-Score', 'Precision', 'Recall', 'F1-Score'],
    'Score': [
        report_dict['Real (0)']['precision'], 
        report_dict['Real (0)']['recall'], 
        report_dict['Real (0)']['f1-score'],
        report_dict['Fake (1)']['precision'], 
        report_dict['Fake (1)']['recall'], 
        report_dict['Fake (1)']['f1-score']
    ],
    'Class': ['Authentic (Real)', 'Authentic (Real)', 'Authentic (Real)', 
              'Synthetic (Fake)', 'Synthetic (Fake)', 'Synthetic (Fake)']
}

df_metrics = pd.DataFrame(metrics_data)

plt.figure(figsize=(8, 6))
ax = sns.barplot(x='Metric', y='Score', hue='Class', data=df_metrics, palette=['#10b981', '#ef4444'])

plt.ylim(0, 1.1) 
plt.title('DeepGuard Model Performance (Cross-Dataset Evaluation)', fontsize=14, pad=15)
plt.ylabel('Score (0.0 to 1.0)', fontsize=12)
plt.xlabel('')
plt.legend(loc='lower right', title='Media Class')

for p in ax.patches:
    ax.annotate(f"{p.get_height():.3f}", 
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='center', xytext=(0, 8), 
                textcoords='offset points', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('../results/metrics_barchart.png', dpi=300)
print(" Saved: metrics_barchart.png in your results folder!")