import os
import glob
import shutil
import time
import warnings
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision import datasets, models
from sklearn.metrics import classification_report, confusion_matrix, cohen_kappa_score, f1_score
from tqdm import tqdm
import numpy as np
import torch.nn.functional as F
warnings.filterwarnings("ignore")

class ClassBalancedFocalLoss(nn.Module):
    def __init__(self, num_classes, samples_per_cls, beta=0.999, gamma=2.0, 
                 label_smoothing=0.05, device='cuda'):
        super(ClassBalancedFocalLoss, self).__init__()
        self.num_classes = num_classes
        self.beta = beta
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        
        effective_num = 1.0 - np.power(beta, samples_per_cls)
        weights = (1.0 - beta) / np.array(effective_num)
        weights = weights / np.sum(weights) * num_classes
        
        self.weights = torch.tensor(weights, dtype=torch.float32).to(device)
    
    def forward(self, logits, targets):
        targets_one_hot = F.one_hot(targets, self.num_classes).float()
        targets_smooth = (1 - self.label_smoothing) * targets_one_hot + \
                        self.label_smoothing / self.num_classes
        
        probs = F.softmax(logits, dim=1)
        
        pt = torch.sum(targets_smooth * probs, dim=1)
        focal_weight = (1 - pt) ** self.gamma
        
        log_probs = F.log_softmax(logits, dim=1)
        ce_loss = -torch.sum(targets_smooth * log_probs, dim=1)
        
        class_weights = self.weights[targets]
        
        focal_loss = focal_weight * ce_loss * class_weights
        
        return focal_loss.mean()

class OrdinalEMDLoss(nn.Module):
    def __init__(self, num_classes):
        super(OrdinalEMDLoss, self).__init__()
        self.num_classes = num_classes
        
    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        
        pred_cdf = torch.cumsum(probs, dim=1)
        
        targets_one_hot = F.one_hot(targets, self.num_classes).float()
        target_cdf = torch.cumsum(targets_one_hot, dim=1)
        
        emd_loss = torch.mean(torch.sum(torch.abs(pred_cdf - target_cdf), dim=1))
        
        return emd_loss

class CostSensitiveLoss(nn.Module):
    def __init__(self, cost_matrix, device='cuda'):
        super(CostSensitiveLoss, self).__init__()
        self.cost_matrix = torch.tensor(cost_matrix, dtype=torch.float32).to(device)
    
    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        
        costs = self.cost_matrix[targets, :]
        probs = F.softmax(logits, dim=1)
        cost_weights = torch.sum(costs * probs, dim=1)
        
        return torch.mean(ce_loss * cost_weights)

class HybridDRLoss(nn.Module):
    def __init__(self, samples_per_cls, num_classes=4, beta=0.999, gamma=2.0,
                 label_smoothing=0.05, ordinal_weight=0.3, use_cost_sensitive=True,
                 device='cuda'):
        super(HybridDRLoss, self).__init__()
        
        self.focal_loss = ClassBalancedFocalLoss(
            num_classes, samples_per_cls, beta, gamma, label_smoothing, device
        )
        
        self.ordinal_loss = OrdinalEMDLoss(num_classes)
        self.ordinal_weight = ordinal_weight
        
        self.use_cost_sensitive = use_cost_sensitive
        if use_cost_sensitive:
            cost_matrix = [
                [1.0, 1.0, 1.2, 1.3],
                [1.0, 1.0, 1.1, 1.2],
                [1.5, 1.3, 1.0, 1.0],
                [1.5, 1.4, 1.0, 1.0]
            ]
            self.cost_loss = CostSensitiveLoss(cost_matrix, device)
            self.cost_weight = 0.1
    
    def forward(self, logits, targets):
        focal_loss = self.focal_loss(logits, targets)
        
        ordinal_loss = self.ordinal_loss(logits, targets)
        
        total_loss = focal_loss + self.ordinal_weight * ordinal_loss
        
        if self.use_cost_sensitive:
            cost_loss = self.cost_loss(logits, targets)
            total_loss += self.cost_weight * cost_loss
        
        return total_loss, focal_loss, ordinal_loss

class QWKEarlyStopping:
    def __init__(self, patience=15, verbose=False, delta=0.001):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_qwk = -1.0
        self.early_stop = False
        self.delta = delta

    def __call__(self, qwk_score):
        if qwk_score > self.best_qwk + self.delta:
            self.best_qwk = qwk_score
            self.counter = 0
            if self.verbose:
                print(f'QWK improved to {qwk_score:.4f}')
        else:
            self.counter += 1
            if self.verbose:
                print(f'QWK EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True

class DRmodel(nn.Module):
    def __init__(self, num_classes=4):
        super(DRmodel, self).__init__()
        self.backbone = models.densenet121(pretrained=True)
        
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        for param in self.backbone.features.denseblock4.parameters():
            param.requires_grad = True
        for param in self.backbone.features.norm5.parameters():
            param.requires_grad = True
            
        num_ftrs = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_ftrs, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

def calculate_class_distribution(train_dataset):
    class_counts = [0] * 4
    
    for _, label in train_dataset:
        class_counts[label] += 1
    
    print("Class distribution:")
    for i, count in enumerate(class_counts):
        print(f"  Class {i}: {count} samples")
    
    return class_counts

def calculate_metrics(y_true, y_pred, class_names):
    qwk = cohen_kappa_score(y_true, y_pred, weights='quadratic')
    f1_macro = f1_score(y_true, y_pred, average='macro')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')
    
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
    return qwk, f1_macro, f1_weighted, report

def evaluate_model_qwk(model, dataloader, device, class_names):
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
    
    qwk, f1_macro, f1_weighted, report = calculate_metrics(all_targets, all_preds, class_names)
    return qwk, f1_macro, f1_weighted, report, all_targets, all_preds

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

def copy_images_from_folder(source_split_dir, dest_split_dir, dataset_name):
    if not os.path.exists(source_split_dir):
        print(f"Warning: {source_split_dir} does not exist. Skipping {dataset_name}.")
        return
    
    for stage in ["0", "2", "3", "4"]:
        source_stage_dir = os.path.join(source_split_dir, stage)
        dest_stage_dir = os.path.join(dest_split_dir, stage)
        
        if not os.path.exists(source_stage_dir):
            print(f"Warning: Stage {stage} not found in {source_split_dir}")
            continue
        
        image_files = [
            f for f in os.listdir(source_stage_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'))
        ]
        
        print(f"Copying {len(image_files)} images from {dataset_name} - {stage}")
        
        for img_file in image_files:
            source_path = os.path.join(source_stage_dir, img_file)
            dest_filename = f"{dataset_name}_{img_file}"
            dest_path = os.path.join(dest_stage_dir, dest_filename)
            
            try:
                shutil.copy2(source_path, dest_path)
            except Exception as e:
                print(f"Error copying {source_path}: {e}")

if __name__ == '__main__':
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"Current CUDA device: {torch.cuda.current_device()}")
        print(f"CUDA device name: {torch.cuda.get_device_name()}")
        print(f"CUDA memory allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
    
    # Use only the already prepared output directory
    output_dir = r'C:\Users\hamsa\OneDrive\Pictures\ML\DR\combined_output_dir'

    print("\nDataset summary:")
    for split in ["train", "test"]:
        print(f"\n{split.upper()} set:")
        split_dir = os.path.join(output_dir, split)
        for stage in ["0", "2", "3", "4"]:
            stage_dir = os.path.join(split_dir, stage)
            if os.path.exists(stage_dir):
                count = len([f for f in os.listdir(stage_dir) 
                           if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'))])
                print(f"  Stage {stage}: {count} images")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. GPU required for training.")
    
    device = torch.device("cuda")
    print(f"Using device: {device} - {torch.cuda.get_device_name()}")

    print("\nCalculating mean and std for training set...")
    temp_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor()
    ])

    train_dataset_for_stats = datasets.ImageFolder(root=os.path.join(output_dir, 'train'), transform=temp_transforms)
    loader = DataLoader(train_dataset_for_stats, batch_size=64, num_workers=0, shuffle=False, pin_memory=False)

    mean, std = get_mean_std(loader, device)
    mean_list = [round(m.item(), 4) for m in mean]
    std_list = [round(s.item(), 4) for s in std]
    print(f"Computed Normalize mean={mean_list}, std={std_list}")

    train_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.RandomRotation(degrees=15),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean_list, std_list)
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean_list, std_list)
    ])

    train_dataset = datasets.ImageFolder(root=os.path.join(output_dir, 'train'), transform=train_transforms)
    test_dataset = datasets.ImageFolder(root=os.path.join(output_dir, 'test'), transform=val_transforms)

    print(f"Classes found: {train_dataset.classes}")
    print(f"Number of classes: {len(train_dataset.classes)}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    samples_per_cls = calculate_class_distribution(train_dataset)
    print(f"Samples per class for CB-Focal: {samples_per_cls}")

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    model = DRmodel(num_classes=len(train_dataset.classes)).to(device)

    criterion = HybridDRLoss(
        samples_per_cls=samples_per_cls,
        num_classes=4,
        beta=0.999,
        gamma=2.0,
        label_smoothing=0.05,
        ordinal_weight=0.3,
        use_cost_sensitive=True,
        device=device
    )

    optimizer = optim.AdamW(
        model.parameters(), 
        lr=0.0001, 
        weight_decay=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8
    )
    
    scheduler = CosineAnnealingLR(optimizer, T_max=25, eta_min=1e-6)
    qwk_early_stopping = QWKEarlyStopping(patience=15, verbose=True, delta=0.001)

    best_qwk = 0.0
    best_acc = 0.0
    best_epoch = 0
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    qwk_scores = []
    focal_losses = []
    ordinal_losses = []

    class_names = ['No_DR', 'Moderate', 'Severe', 'PDR']

    print(f"\n=== TRAINING WITH QWK-OPTIMIZED APPROACH ===")
    print(f"Primary Metric: Quadratic Weighted Kappa (QWK)")
    print(f"Early Stopping: QWK-based with patience=15")
    print(f"Model Selection: Best QWK Score")

    for epoch in range(75):
        print(f"\nEpoch {epoch+1}/75")
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Learning Rate: {current_lr:.6f}")
        
        for phase in ['train', 'test']:
            if phase == 'train':
                model.train()
                dataloader = train_loader
            else:
                model.eval()
                dataloader = test_loader

            running_loss = 0.0
            running_focal_loss = 0.0
            running_ordinal_loss = 0.0
            running_corrects = 0

            for inputs, labels in tqdm(dataloader, desc=phase):
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                
                optimizer.zero_grad()
                
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss, focal_loss, ordinal_loss = criterion(outputs, labels)
                    
                    if phase == 'train':
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
                running_focal_loss += focal_loss.item() * inputs.size(0)
                running_ordinal_loss += ordinal_loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            dataset_size = len(train_dataset) if phase == 'train' else len(test_dataset)
            epoch_loss = running_loss / dataset_size
            epoch_focal_loss = running_focal_loss / dataset_size
            epoch_ordinal_loss = running_ordinal_loss / dataset_size
            epoch_acc = running_corrects.double() / dataset_size

            print(f'{phase} Loss: {epoch_loss:.4f} (Focal: {epoch_focal_loss:.4f}, Ordinal: {epoch_ordinal_loss:.4f}) Acc: {epoch_acc:.4f}')
            
            if phase == 'train':
                train_losses.append(epoch_loss)
                train_accs.append(epoch_acc.item())
                focal_losses.append(epoch_focal_loss)
                ordinal_losses.append(epoch_ordinal_loss)
            else:
                val_losses.append(epoch_loss)
                val_accs.append(epoch_acc.item())
                
                qwk, f1_macro, f1_weighted, report = evaluate_model_qwk(model, test_loader, device, class_names)
                qwk_scores.append(qwk)
                
                print(f'*** QWK: {qwk:.4f} *** F1-Macro: {f1_macro:.4f} F1-Weighted: {f1_weighted:.4f}')
                
                if qwk > best_qwk:
                    best_qwk = qwk
                    best_acc = epoch_acc
                    best_epoch = epoch
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'qwk': qwk,
                        'accuracy': epoch_acc.item(),
                        'f1_macro': f1_macro,
                        'f1_weighted': f1_weighted,
                        'class_names': class_names,
                        'mean': mean_list,
                        'std': std_list,
                        'samples_per_cls': samples_per_cls
                    }, 'best_qwk_dr_model.pth')
                    print(f'*** NEW BEST QWK MODEL SAVED: {best_qwk:.4f} ***')
                
                qwk_early_stopping(qwk)
                if qwk_early_stopping.early_stop:
                    print(f"QWK-based Early Stopping at epoch {epoch+1}")
                    print(f"Best QWK: {best_qwk:.4f} at epoch {best_epoch+1}")
                    break
        
        if qwk_early_stopping.early_stop:
            break
        
        scheduler.step()

    print(f"\n=== FINAL QWK-OPTIMIZED EVALUATION ===")
    model.load_state_dict(torch.load('best_qwk_dr_model.pth')['model_state_dict'])
    final_qwk, final_f1_macro, final_f1_weighted, final_report, y_true, y_pred = evaluate_model_qwk(
        model, test_loader, device, class_names
    )

    print(f"BEST QWK SCORE: {final_qwk:.4f} (Epoch {best_epoch+1})")
    print(f"Best F1-Macro: {final_f1_macro:.4f}")
    print(f"Best F1-Weighted: {final_f1_weighted:.4f}")
    print(f"Best Accuracy: {best_acc:.4f}")

    print(f"\n=== QWK-OPTIMIZED PER-CLASS PERFORMANCE ===")
    for class_name in class_names:
        if class_name in final_report:
            print(f"{class_name}: Precision={final_report[class_name]['precision']:.3f}, "
                  f"Recall={final_report[class_name]['recall']:.3f}, "
                  f"F1={final_report[class_name]['f1-score']:.3f}")

    print(f"\n=== CONFUSION MATRIX (QWK-OPTIMIZED) ===")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)
    
    print(f"\n=== QWK INTERPRETATION ===")
    if final_qwk >= 0.9:
        print("QWK ≥ 0.9: Almost Perfect Agreement")
    elif final_qwk >= 0.8:
        print("QWK ≥ 0.8: Strong Agreement")
    elif final_qwk >= 0.6:
        print("QWK ≥ 0.6: Moderate Agreement")
    elif final_qwk >= 0.4:
        print("QWK ≥ 0.4: Fair Agreement")
    else:
        print("QWK < 0.4: Poor Agreement")

    model_info = {
        'state_dict': model.state_dict(),
        'class_names': class_names,
        'num_classes': len(class_names),
        'mean': mean_list,
        'std': std_list,
        'samples_per_cls': samples_per_cls,
        'best_qwk': final_qwk,
        'best_epoch': best_epoch,
        'best_accuracy': best_acc.item(),
        'best_f1_macro': final_f1_macro,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
        'qwk_scores': qwk_scores,
        'focal_losses': focal_losses,
        'ordinal_losses': ordinal_losses,
        'final_report': final_report,
        'optimization_approach': 'QWK_FOCUSED',
        'early_stopping_metric': 'quadratic_weighted_kappa',
        'hybrid_loss_config': {
            'beta': 0.999,
            'gamma': 2.0,
            'label_smoothing': 0.05,
            'ordinal_weight': 0.3,
            'use_cost_sensitive': True,
            'cost_weight': 0.1
        }
    }
    
    torch.save(model_info, 'qwk_optimized_dr_model_complete.pth')
    print('QWK-optimized model with metadata saved to qwk_optimized_dr_model_complete.pth')
    print(f'QWK-FOCUSED TRAINING COMPLETED - BEST QWK: {final_qwk:.4f}')
