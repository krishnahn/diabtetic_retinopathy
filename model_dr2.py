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
warnings.filterwarnings("ignore")

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss
        
        if self.reduction == 'mean':
            return torch.mean(F_loss)
        elif self.reduction == 'sum':
            return torch.sum(F_loss)
        else:
            return F_loss

class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0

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

def calculate_metrics(y_true, y_pred, class_names):
    qwk = cohen_kappa_score(y_true, y_pred, weights='quadratic')
    f1_macro = f1_score(y_true, y_pred, average='macro')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')
    
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
    return qwk, f1_macro, f1_weighted, report

def evaluate_model(model, dataloader, device, class_names):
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
    
    dr_unified_dir = r'C:\Users\hamsa\OneDrive\Pictures\ML\DR\dr_unified_v2'
    augmented_dir = r'C:\Users\hamsa\OneDrive\Pictures\ML\DR\augmented_resized_V2'
    output_dir = r'C:\Users\hamsa\OneDrive\Pictures\ML\DR\combined_output_dir'

    dataset_exists = (
        os.path.exists(os.path.join(output_dir, 'train')) and 
        os.path.exists(os.path.join(output_dir, 'test')) and
        any(os.listdir(os.path.join(output_dir, 'train'))) and
        any(os.listdir(os.path.join(output_dir, 'test')))
    )

    if not dataset_exists:
        print("Creating combined dataset...")
        for split in ["train", "test"]:
            for stage in ["0", "2", "3", "4"]:
                os.makedirs(os.path.join(output_dir, split, stage), exist_ok=True)

        print("Combining datasets from dr_unified_v2 and augmented_resized_V2...")

        for split in ["train", "test"]:
            dr_unified_split = os.path.join(dr_unified_dir, split)
            output_split = os.path.join(output_dir, split)
            copy_images_from_folder(dr_unified_split, output_split, "dr_unified")
            
            augmented_split = os.path.join(augmented_dir, split)
            copy_images_from_folder(augmented_split, output_split, "augmented")

        print("Dataset combination complete.")
    else:
        print("Combined dataset already exists. Skipping dataset creation.")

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

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    model = DRmodel(num_classes=len(train_dataset.classes)).to(device)

    criterion = FocalLoss(gamma=2.0, alpha=0.25, reduction='mean')
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)
    early_stopping = EarlyStopping(patience=10, verbose=True)

    best_qwk = 0.0
    best_acc = 0.0
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    qwk_scores = []

    class_names = ['No_DR', 'Moderate', 'Severe', 'PDR']

    for epoch in range(50):
        print(f"\nEpoch {epoch+1}/50")
        
        for phase in ['train', 'test']:
            if phase == 'train':
                model.train()
                dataloader = train_loader
            else:
                model.eval()
                dataloader = test_loader

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in tqdm(dataloader, desc=phase):
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                
                optimizer.zero_grad()
                
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    
                    if phase == 'train':
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            dataset_size = len(train_dataset) if phase == 'train' else len(test_dataset)
            epoch_loss = running_loss / dataset_size
            epoch_acc = running_corrects.double() / dataset_size

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            
            if phase == 'train':
                train_losses.append(epoch_loss)
                train_accs.append(epoch_acc.item())
            else:
                val_losses.append(epoch_loss)
                val_accs.append(epoch_acc.item())
                
                qwk, f1_macro, f1_weighted, report = evaluate_model(model, test_loader, device, class_names)
                qwk_scores.append(qwk)
                
                print(f'QWK: {qwk:.4f} F1-Macro: {f1_macro:.4f} F1-Weighted: {f1_weighted:.4f}')
                
                if qwk > best_qwk:
                    best_qwk = qwk
                    best_acc = epoch_acc
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'qwk': qwk,
                        'accuracy': epoch_acc.item(),
                        'f1_macro': f1_macro,
                        'class_names': class_names,
                        'mean': mean_list,
                        'std': std_list
                    }, 'best_dr_model.pth')
                    print(f'New best model saved with QWK: {best_qwk:.4f}')
                
                early_stopping(epoch_loss, model)
                if early_stopping.early_stop:
                    print("Early stopping")
                    break
        
        if early_stopping.early_stop:
            break
        
        scheduler.step()

    print("\nFinal Evaluation:")
    model.load_state_dict(torch.load('best_dr_model.pth')['model_state_dict'])
    final_qwk, final_f1_macro, final_f1_weighted, final_report, y_true, y_pred = evaluate_model(
        model, test_loader, device, class_names
    )

    print(f"Best QWK: {final_qwk:.4f}")
    print(f"Best F1-Macro: {final_f1_macro:.4f}")
    print(f"Best F1-Weighted: {final_f1_weighted:.4f}")
    print(f"Best Accuracy: {best_acc:.4f}")

    print("\nPer-class Performance:")
    for i, class_name in enumerate(class_names):
        if class_name in final_report:
            print(f"{class_name}: Precision={final_report[class_name]['precision']:.3f}, "
                  f"Recall={final_report[class_name]['recall']:.3f}, "
                  f"F1={final_report[class_name]['f1-score']:.3f}")

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)

    model_info = {
        'state_dict': model.state_dict(),
        'class_names': class_names,
        'num_classes': len(class_names),
        'mean': mean_list,
        'std': std_list,
        'best_qwk': final_qwk,
        'best_accuracy': best_acc.item(),
        'best_f1_macro': final_f1_macro,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
        'qwk_scores': qwk_scores,
        'final_report': final_report
    }
    
    torch.save(model_info, 'dr_model_complete.pth')
    print('Complete model with metadata saved to dr_model_complete.pth')
    print(f'Training completed - Best QWK: {final_qwk:.4f}, Best Accuracy: {best_acc:.4f}')
