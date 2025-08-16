import os
import hydra
import pytorch_lightning as pl
from omegaconf import DictConfig
import torch
from torch.utils.data import DataLoader
import wandb

from models.zero_shot_segmenter import ZeroShotSegmenter
from data.dataset import MedicalImageDataset
from utils.metrics import calculate_metrics
from utils.transforms import get_transforms

class ZeroShotSegmentation(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = ZeroShotSegmenter(config)
        self.loss_fn = torch.nn.BCEWithLogitsLoss()
        
    def forward(self, images, prompts):
        return self.model(images, prompts)
    
    def training_step(self, batch, batch_idx):
        images = batch['image']
        masks = batch['mask']
        prompts = batch['prompt']
        
        # Forward pass
        pred_masks = self(images, prompts)
        loss = self.loss_fn(pred_masks, masks)
        
        # Calculate metrics
        metrics = calculate_metrics(pred_masks.sigmoid(), masks)
        metrics['loss'] = loss
        
        # Log metrics
        self.log_dict({f'train/{k}': v for k, v in metrics.items()})
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        images = batch['image']
        masks = batch['mask']
        prompts = batch['prompt']
        
        # Forward pass
        pred_masks = self(images, prompts)
        loss = self.loss_fn(pred_masks, masks)
        
        # Calculate metrics
        metrics = calculate_metrics(pred_masks.sigmoid(), masks)
        metrics['loss'] = loss
        
        # Log metrics
        self.log_dict({f'val/{k}': v for k, v in metrics.items()})
        
        return metrics
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config.training.epochs
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': scheduler,
            'monitor': 'val/loss'
        }

@hydra.main(config_path="../configs", config_name="config")
def main(config: DictConfig):
    pl.seed_everything(42)
    
    # Initialize wandb
    wandb.init(
        project=config.logging.wandb_project,
        config=config
    )
    
    # Create transforms
    train_transform = get_transforms(config, 'train')
    val_transform = get_transforms(config, 'val')
    
    # Create datasets
    train_dataset = MedicalImageDataset(config, 'train', train_transform)
    val_dataset = MedicalImageDataset(config, 'val', val_transform)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers
    )
    
    # Initialize model and trainer
    model = ZeroShotSegmentation(config)
    trainer = pl.Trainer(
        max_epochs=config.training.epochs,
        accelerator='auto',
        devices=1,
        logger=pl.loggers.WandbLogger(),
        callbacks=[
            pl.callbacks.ModelCheckpoint(
                dirpath=config.logging.checkpoint_dir,
                monitor='val/loss',
                mode='min'
            ),
            pl.callbacks.LearningRateMonitor()
        ]
    )
    
    # Train model
    trainer.fit(model, train_loader, val_loader)

if __name__ == "__main__":
    main()
