import torch
import torch.nn as nn
from torchvision import models

class DRClassifier(nn.Module):
    def __init__(self, num_classes=4, dropout_rate_1=0.5, dropout_rate_2=0.3, pretrained=True):
        super(DRClassifier, self).__init__()
        self.backbone = models.densenet121(pretrained=pretrained)
        
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        for param in self.backbone.features.denseblock4.parameters():
            param.requires_grad = True
        for param in self.backbone.features.norm5.parameters():
            param.requires_grad = True
            
        num_ftrs = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout_rate_1),
            nn.Linear(num_ftrs, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate_2),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)
    
    def unfreeze_all_layers(self):
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def freeze_backbone(self):
        for param in self.backbone.features.parameters():
            param.requires_grad = False

class ModelBuilder:
    @staticmethod
    def build_densenet121(num_classes, dropout_rate_1=0.5, dropout_rate_2=0.3, pretrained=True):
        return DRClassifier(num_classes, dropout_rate_1, dropout_rate_2, pretrained)
    
    @staticmethod
    def load_model(model_path, model_class, num_classes, device):
        model = model_class(num_classes=num_classes)
        checkpoint = torch.load(model_path, map_location=device)
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
            
        return model
