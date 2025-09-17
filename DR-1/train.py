import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import datasets
from tqdm import tqdm
import warnings

from config import Config
from model import ModelBuilder
from data_utils import DataProcessor, TransformManager, DataLoaderManager
from callbacks import FocalLoss, EarlyStopping, ModelCheckpoint, MetricsCalculator, LearningRateLogger
from utils import get_mean_std, evaluate_model, print_metrics, print_confusion_matrix, save_model_info

warnings.filterwarnings("ignore")

def main():
    config = Config()
    
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"Current CUDA device: {torch.cuda.current_device()}")
        print(f"CUDA device name: {torch.cuda.get_device_name()}")
        print(f"CUDA memory allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
    
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. GPU required for training.")
    
    device = torch.device("cuda")
    print(f"Using device: {device} - {torch.cuda.get_device_name()}")
    
    data_processor = DataProcessor(config)
    data_processor.create_combined_dataset()
    data_processor.print_dataset_summary()
    
    transform_manager = TransformManager(config)
    
    print("\nCalculating mean and std for training set...")
    temp_transforms = transform_manager.get_temp_transforms()
    train_dataset_for_stats = datasets.ImageFolder(
        root=os.path.join(config.OUTPUT_DIR, 'train'), 
        transform=temp_transforms
    )
    
    dataloader_manager = DataLoaderManager(config)
    stats_loader = dataloader_manager.get_stats_loader(train_dataset_for_stats)
    
    mean, std = get_mean_std(stats_loader, device)
    mean_list = [round(m.item(), 4) for m in mean]
    std_list = [round(s.item(), 4) for s in std]
    print(f"Computed Normalize mean={mean_list}, std={std_list}")
    
    train_transforms = transform_manager.get_train_transforms(mean_list, std_list)
    val_transforms = transform_manager.get_val_transforms(mean_list, std_list)
    
    train_dataset = datasets.ImageFolder(
        root=os.path.join(config.OUTPUT_DIR, 'train'), 
        transform=train_transforms
    )
    test_dataset = datasets.ImageFolder(
        root=os.path.join(config.OUTPUT_DIR, 'test'), 
        transform=val_transforms
    )
    
    print(f"Classes found: {train_dataset.classes}")
    print(f"Number of classes: {len(train_dataset.classes)}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    train_loader, test_loader = dataloader_manager.create_data_loaders(train_dataset, test_dataset)
    
    model = ModelBuilder.build_densenet121(
        num_classes=len(train_dataset.classes),
        dropout_rate_1=config.DROPOUT_RATE_1,
        dropout_rate_2=config.DROPOUT_RATE_2
    ).to(device)
    
    criterion = FocalLoss(gamma=config.FOCAL_GAMMA, alpha=config.FOCAL_ALPHA, reduction='mean')
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.SCHEDULER_T_MAX, eta_min=config.SCHEDULER_ETA_MIN)
    early_stopping = EarlyStopping(patience=config.EARLY_STOPPING_PATIENCE, verbose=True)
    model_checkpoint = ModelCheckpoint(config.MODEL_SAVE_PATH, monitor='qwk', verbose=True)
    metrics_calculator = MetricsCalculator(config.CLASS_NAMES)
    lr_logger = LearningRateLogger()
    
    best_qwk = 0.0
    best_acc = 0.0
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    qwk_scores = []
    
    for epoch in range(config.NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}")
        current_lr = lr_logger.log(optimizer)
        print(f"Learning Rate: {current_lr:.6f}")
        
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
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.GRADIENT_CLIP_NORM)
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
                
                metrics, y_true, y_pred = evaluate_model(model, test_loader, device, metrics_calculator)
                qwk_scores.append(metrics['qwk'])
                
                print(f"QWK: {metrics['qwk']:.4f} F1-Macro: {metrics['f1_macro']:.4f} F1-Weighted: {metrics['f1_weighted']:.4f}")
                
                model_checkpoint(
                    metrics['qwk'], 
                    model, 
                    epoch, 
                    optimizer, 
                    {
                        'accuracy': epoch_acc.item(),
                        'f1_macro': metrics['f1_macro'],
                        'class_names': config.CLASS_NAMES,
                        'mean': mean_list,
                        'std': std_list
                    }
                )
                
                if metrics['qwk'] > best_qwk:
                    best_qwk = metrics['qwk']
                    best_acc = epoch_acc
                
                early_stopping(epoch_loss, model)
                if early_stopping.early_stop:
                    print("Early stopping")
                    break
        
        if early_stopping.early_stop:
            break
        
        scheduler.step()
    
    print("\nFinal Evaluation:")
    best_model_checkpoint = torch.load(config.MODEL_SAVE_PATH)
    model.load_state_dict(best_model_checkpoint['model_state_dict'])
    
    final_metrics, y_true, y_pred = evaluate_model(model, test_loader, device, metrics_calculator)
    
    print_metrics(final_metrics, config.CLASS_NAMES)
    print_confusion_matrix(y_true, y_pred)
    
    save_model_info(
        model, config.CLASS_NAMES, mean_list, std_list, final_metrics,
        train_losses, val_losses, train_accs, val_accs, qwk_scores,
        config.COMPLETE_MODEL_PATH
    )
    
    print(f'Training completed - Best QWK: {best_qwk:.4f}, Best Accuracy: {best_acc:.4f}')

if __name__ == '__main__':
    main()
