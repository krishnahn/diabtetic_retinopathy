import os
import shutil
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision import datasets

class DataProcessor:
    def __init__(self, config):
        self.config = config
        
    def copy_images_from_folder(self, source_split_dir, dest_split_dir, dataset_name):
        if not os.path.exists(source_split_dir):
            print(f"Warning: {source_split_dir} does not exist. Skipping {dataset_name}.")
            return
        
        for stage in self.config.STAGES:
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
    
    def create_combined_dataset(self):
        dataset_exists = (
            os.path.exists(os.path.join(self.config.OUTPUT_DIR, 'train')) and 
            os.path.exists(os.path.join(self.config.OUTPUT_DIR, 'test')) and
            any(os.listdir(os.path.join(self.config.OUTPUT_DIR, 'train'))) and
            any(os.listdir(os.path.join(self.config.OUTPUT_DIR, 'test')))
        )

        if not dataset_exists:
            print("Creating combined dataset...")
            for split in ["train", "test"]:
                for stage in self.config.STAGES:
                    os.makedirs(os.path.join(self.config.OUTPUT_DIR, split, stage), exist_ok=True)

            print("Combining datasets...")

            for split in ["train", "test"]:
                dr_unified_split = os.path.join(self.config.DR_UNIFIED_DIR, split)
                output_split = os.path.join(self.config.OUTPUT_DIR, split)
                self.copy_images_from_folder(dr_unified_split, output_split, "dr_unified")
                
                augmented_split = os.path.join(self.config.AUGMENTED_DIR, split)
                self.copy_images_from_folder(augmented_split, output_split, "augmented")

            print("Dataset combination complete.")
        else:
            print("Combined dataset already exists. Skipping dataset creation.")
    
    def print_dataset_summary(self):
        print("\nDataset summary:")
        for split in ["train", "test"]:
            print(f"\n{split.upper()} set:")
            split_dir = os.path.join(self.config.OUTPUT_DIR, split)
            for stage in self.config.STAGES:
                stage_dir = os.path.join(split_dir, stage)
                if os.path.exists(stage_dir):
                    count = len([f for f in os.listdir(stage_dir) 
                               if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'))])
                    print(f"  Stage {stage}: {count} images")

class TransformManager:
    def __init__(self, config):
        self.config = config
        
    def get_temp_transforms(self):
        return transforms.Compose([
            transforms.Resize((self.config.RESIZE_SIZE, self.config.RESIZE_SIZE)),
            transforms.CenterCrop(self.config.IMAGE_SIZE),
            transforms.ToTensor()
        ])
    
    def get_train_transforms(self, mean, std):
        return transforms.Compose([
            transforms.Resize((self.config.RESIZE_SIZE, self.config.RESIZE_SIZE)),
            transforms.CenterCrop(self.config.IMAGE_SIZE),
            transforms.RandomRotation(degrees=self.config.RANDOM_ROTATION_DEGREES),
            transforms.RandomHorizontalFlip(p=self.config.HORIZONTAL_FLIP_PROB),
            transforms.RandomVerticalFlip(p=self.config.VERTICAL_FLIP_PROB),
            transforms.ColorJitter(
                brightness=self.config.COLOR_JITTER_BRIGHTNESS,
                contrast=self.config.COLOR_JITTER_CONTRAST,
                saturation=self.config.COLOR_JITTER_SATURATION,
                hue=self.config.COLOR_JITTER_HUE
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
    
    def get_val_transforms(self, mean, std):
        return transforms.Compose([
            transforms.Resize((self.config.RESIZE_SIZE, self.config.RESIZE_SIZE)),
            transforms.CenterCrop(self.config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

class DataLoaderManager:
    def __init__(self, config):
        self.config = config
        
    def create_data_loaders(self, train_dataset, test_dataset):
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config.BATCH_SIZE, 
            shuffle=True, 
            num_workers=self.config.NUM_WORKERS, 
            pin_memory=self.config.PIN_MEMORY
        )
        
        test_loader = DataLoader(
            test_dataset, 
            batch_size=self.config.BATCH_SIZE, 
            shuffle=False, 
            num_workers=self.config.NUM_WORKERS, 
            pin_memory=self.config.PIN_MEMORY
        )
        
        return train_loader, test_loader
    
    def get_stats_loader(self, dataset):
        return DataLoader(
            dataset, 
            batch_size=64, 
            num_workers=self.config.NUM_WORKERS, 
            shuffle=False, 
            pin_memory=False
        )
