import os

class Config:
    DR_UNIFIED_DIR = r'C:\Users\hamsa\OneDrive\Pictures\ML\DR\dr_unified_v2'
    AUGMENTED_DIR = r'C:\Users\hamsa\OneDrive\Pictures\ML\DR\augmented_resized_V2'
    OUTPUT_DIR = r'C:\Users\hamsa\OneDrive\Pictures\ML\DR\combined_output_dir'
    
    IMAGE_SIZE = 224
    RESIZE_SIZE = 256
    BATCH_SIZE = 32
    NUM_EPOCHS = 50
    NUM_WORKERS = 0
    PIN_MEMORY = True
    
    LEARNING_RATE = 0.0001
    WEIGHT_DECAY = 1e-4
    DROPOUT_RATE_1 = 0.5
    DROPOUT_RATE_2 = 0.3
    
    FOCAL_ALPHA = 0.25
    FOCAL_GAMMA = 2.0
    
    SCHEDULER_T_MAX = 20
    SCHEDULER_ETA_MIN = 1e-6
    
    EARLY_STOPPING_PATIENCE = 10
    GRADIENT_CLIP_NORM = 1.0
    
    CLASS_NAMES = ['No_DR', 'Moderate', 'Severe', 'PDR']
    NUM_CLASSES = 4
    STAGES = ["0", "2", "3", "4"]
    
    RANDOM_ROTATION_DEGREES = 15
    HORIZONTAL_FLIP_PROB = 0.5
    VERTICAL_FLIP_PROB = 0.2
    COLOR_JITTER_BRIGHTNESS = 0.2
    COLOR_JITTER_CONTRAST = 0.2
    COLOR_JITTER_SATURATION = 0.2
    COLOR_JITTER_HUE = 0.1
    
    MODEL_SAVE_PATH = 'best_dr_model.pth'
    COMPLETE_MODEL_PATH = 'dr_model_complete.pth'
    CHECKPOINT_PATH = 'checkpoint.pt'
