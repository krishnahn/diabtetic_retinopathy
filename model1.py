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
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from callbacks1 import EarlyStopping, FocalLoss
warnings.filterwarnings("ignore")
import numpy as np

if __name__ == '__main__':
    # Check GPU availability
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"Current CUDA device: {torch.cuda.current_device()}")
        print(f"CUDA device name: {torch.cuda.get_device_name()}")
        print(f"CUDA memory allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
    
    # Updated dataset directories
    dr_unified_dir = r'C:\Users\hamsa\OneDrive\Pictures\ML\DR\dr_unified_v2'
    augmented_dir = r'C:\Users\hamsa\OneDrive\Pictures\ML\DR\augmented_resized_V2'
    output_dir = r'C:\Users\hamsa\OneDrive\Pictures\ML\DR\combined_output_dir'

    # Check if dataset combination already exists
    dataset_exists = (
        os.path.exists(os.path.join(output_dir, 'train')) and 
        os.path.exists(os.path.join(output_dir, 'test')) and
        any(os.listdir(os.path.join(output_dir, 'train'))) and
        any(os.listdir(os.path.join(output_dir, 'test')))
    )

    if not dataset_exists:
        print("Creating combined dataset...")
        # Create output directory structure for 4 classes only
        for split in ["train", "test"]:
            for stage in ["0", "2", "3", "4"]:  # Removed "5"
                os.makedirs(os.path.join(output_dir, split, stage), exist_ok=True)

        print("Combining datasets from dr_unified_v2 and augmented_resized_V2...")

        # Function to copy images from source to destination
        def copy_images_from_folder(source_split_dir, dest_split_dir, dataset_name):
            if not os.path.exists(source_split_dir):
                print(f"Warning: {source_split_dir} does not exist. Skipping {dataset_name}.")
                return
            
            for stage in ["0", "2", "3", "4"]:  # Only process 4 classes
                source_stage_dir = os.path.join(source_split_dir, stage)
                dest_stage_dir = os.path.join(dest_split_dir, stage)
                
                if not os.path.exists(source_stage_dir):
                    print(f"Warning: Stage {stage} not found in {source_split_dir}")
                    continue
                
                # Get all image files
                image_files = [
                    f for f in os.listdir(source_stage_dir)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'))
                ]
                
                print(f"Copying {len(image_files)} images from {dataset_name} - {split}/{stage}")
                
                for img_file in image_files:
                    source_path = os.path.join(source_stage_dir, img_file)
                    # Add prefix to avoid filename conflicts
                    dest_filename = f"{dataset_name}_{img_file}"
                    dest_path = os.path.join(dest_stage_dir, dest_filename)
                    
                    try:
                        shutil.copy2(source_path, dest_path)
                    except Exception as e:
                        print(f"Error copying {source_path}: {e}")

        # Copy from both datasets
        for split in ["train", "test"]:
            # Copy from dr_unified_v2
            dr_unified_split = os.path.join(dr_unified_dir, split)
            output_split = os.path.join(output_dir, split)
            copy_images_from_folder(dr_unified_split, output_split, "dr_unified")
            
            # Copy from augmented_resized_V2
            augmented_split = os.path.join(augmented_dir, split)
            copy_images_from_folder(augmented_split, output_split, "augmented")

        print("Dataset combination complete.")
    else:
        print("Combined dataset already exists. Skipping dataset creation.")

    # Verify the combined dataset
    print("\nDataset summary:")
    for split in ["train", "test"]:
        print(f"\n{split.upper()} set:")
        split_dir = os.path.join(output_dir, split)
        for stage in ["0", "2", "3", "4"]:  # Only show 4 classes
            stage_dir = os.path.join(split_dir, stage)
            if os.path.exists(stage_dir):
                count = len([f for f in os.listdir(stage_dir) 
                           if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'))])
                print(f"  Stage {stage}: {count} images")

    print("\nCalculating mean and std for training set...")

    temp_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor()
    ])

    train_dataset_for_stats = datasets.ImageFolder(root=os.path.join(output_dir, 'train'), transform=temp_transforms)
    loader = DataLoader(train_dataset_for_stats, batch_size=128, num_workers=0, shuffle=False, pin_memory=False)

    # Force GPU usage
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. GPU required for training.")
    
    device = torch.device("cuda")
    print(f"Using device: {device} - {torch.cuda.get_device_name()}")

    def get_mean_std(loader):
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

    mean, std = get_mean_std(loader)
    mean_list = [round(m.item(), 4) for m in mean]
    std_list = [round(s.item(), 4) for s in std]
    print(f"Computed Normalize mean={mean_list}, std={std_list}")

    train_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.RandomRotation(degrees=15),
        transforms.RandomHorizontalFlip(p=0.5),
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

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

    class DRmodel(nn.Module):
        def __init__(self, num_classes=4):  # Explicitly set to 4 classes
            super(DRmodel, self).__init__()
            self.model = models.densenet121(pretrained=True)
            for param in self.model.parameters():
                param.requires_grad = False
            
            # Unfreeze last few layers for fine-tuning
            for param in self.model.features.denseblock4.parameters():
                param.requires_grad = True
            for param in self.model.features.norm5.parameters():
                param.requires_grad = True
                
            num_ftrs = self.model.classifier.in_features
            self.model.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_ftrs, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, num_classes)
            )
        
        def forward(self, x):
            return self.model(x)

    model = DRmodel(num_classes=len(train_dataset.classes)).to(device)

    # Fix numpy compatibility
    if not hasattr(np, 'Inf'):
        np.Inf = np.inf

    criterion = FocalLoss(gamma=2.0, alpha=0.25, reduction='mean')
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=15, eta_min=1e-6)
    early_stopping = EarlyStopping(patience=7, verbose=True)

    best_acc = 0.0
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    for epoch in range(20):  # Increased epochs for larger dataset
        print(f"\nEpoch {epoch+1}/20")
        epoch_metrics = {}
        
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
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                optimizer.zero_grad()
                
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    
                    if phase == 'train':
                        loss.backward()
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
                
                # Save best model
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    torch.save(model.state_dict(), 'best_dr_model.pth')
                    print(f'New best model saved with accuracy: {best_acc:.4f}')
                
                early_stopping(epoch_loss, model)
                if early_stopping.early_stop:
                    print("Early stopping")
                    break
        
        if early_stopping.early_stop:
            break
        
        scheduler.step()

    # Save final model
    torch.save(model.state_dict(), 'final_dr_model.pth')
    print('Final model saved to final_dr_model.pth')

    # Save complete model with metadata
    class_names = train_dataset.classes
    model_info = {
        'state_dict': model.state_dict(),
        'class_names': class_names,
        'num_classes': len(class_names),
        'mean': mean_list,
        'std': std_list,
        'best_accuracy': best_acc.item(),
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs
    }
    
    torch.save(model_info, 'dr_model_complete.pth')
    print('Complete model with metadata saved to dr_model_complete.pth')
    print(f'Best validation accuracy achieved: {best_acc:.4f}')

