import torch
import numpy as np
from sklearn.metrics import confusion_matrix

def get_mean_std(loader, device):
    nimages = 0
    mean = torch.zeros(3, device=device)
    std = torch.zeros(3, device=device)
    
    for images, _ in loader:
        images = images.to(device)
        batch_samples = images.size(0)
        images = images.view(batch_samples, 3, -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        nimages += batch_samples
    
    mean /= nimages
    std /= nimages
    return mean, std

def evaluate_model(model, dataloader, device, metrics_calculator):
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
    
    metrics = metrics_calculator.calculate_metrics(all_targets, all_preds)
    return metrics, all_targets, all_preds

def print_metrics(metrics, class_names):
    print(f"QWK: {metrics['qwk']:.4f}")
    print(f"F1-Macro: {metrics['f1_macro']:.4f}")
    print(f"F1-Weighted: {metrics['f1_weighted']:.4f}")
    
    print("\nPer-class Performance:")
    report = metrics['classification_report']
    for class_name in class_names:
        if class_name in report:
            print(f"{class_name}: Precision={report[class_name]['precision']:.3f}, "
                  f"Recall={report[class_name]['recall']:.3f}, "
                  f"F1={report[class_name]['f1-score']:.3f}")

def print_confusion_matrix(y_true, y_pred):
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)

def save_model_info(model, class_names, mean_list, std_list, metrics, 
                   train_losses, val_losses, train_accs, val_accs, qwk_scores, filepath):
    model_info = {
        'state_dict': model.state_dict(),
        'class_names': class_names,
        'num_classes': len(class_names),
        'mean': mean_list,
        'std': std_list,
        'best_qwk': metrics['qwk'],
        'best_f1_macro': metrics['f1_macro'],
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
        'qwk_scores': qwk_scores,
        'final_report': metrics['classification_report']
    }
    
    torch.save(model_info, filepath)
    print(f'Complete model with metadata saved to {filepath}')
