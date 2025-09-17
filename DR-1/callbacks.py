import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score, classification_report

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss

        if self.reduction == 'mean':
            return torch.mean(F_loss)
        elif self.reduction == 'sum':
            return torch.sum(F_loss)
        else:
            return F_loss

class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0, path='checkpoint.pt', trace_func=print):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            self.trace_func(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model ...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

class ModelCheckpoint:
    def __init__(self, filepath, monitor='qwk', verbose=True, save_best_only=True, mode='max'):
        self.filepath = filepath
        self.monitor = monitor
        self.verbose = verbose
        self.save_best_only = save_best_only
        self.mode = mode
        self.best_score = -np.inf if mode == 'max' else np.inf
        
    def __call__(self, current_score, model, epoch, optimizer=None, additional_info=None):
        if self.mode == 'max':
            is_better = current_score > self.best_score
        else:
            is_better = current_score < self.best_score
            
        if not self.save_best_only or is_better:
            if is_better:
                self.best_score = current_score
                
            save_dict = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_score': self.best_score,
                'current_score': current_score
            }
            
            if optimizer is not None:
                save_dict['optimizer_state_dict'] = optimizer.state_dict()
                
            if additional_info is not None:
                save_dict.update(additional_info)
                
            torch.save(save_dict, self.filepath)
            
            if self.verbose and is_better:
                print(f'Model checkpoint saved: {self.monitor} improved to {current_score:.4f}')

class MetricsCalculator:
    def __init__(self, class_names):
        self.class_names = class_names
        
    def calculate_metrics(self, y_true, y_pred):
        qwk = cohen_kappa_score(y_true, y_pred, weights='quadratic')
        f1_macro = f1_score(y_true, y_pred, average='macro')
        f1_weighted = f1_score(y_true, y_pred, average='weighted')
        
        report = classification_report(y_true, y_pred, target_names=self.class_names, output_dict=True)
        
        return {
            'qwk': qwk,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'classification_report': report
        }

class LearningRateLogger:
    def __init__(self):
        self.lr_history = []
        
    def log(self, optimizer):
        current_lr = optimizer.param_groups[0]['lr']
        self.lr_history.append(current_lr)
        return current_lr
        
    def get_history(self):
        return self.lr_history
