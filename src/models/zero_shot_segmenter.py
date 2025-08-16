import torch
import torch.nn as nn
import clip
from .unet import UNet

class ZeroShotSegmenter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Initialize CLIP model
        self.clip_model, _ = clip.load(config.model.clip_model)
        self.clip_model.eval()  # Freeze CLIP weights
        for param in self.clip_model.parameters():
            param.requires_grad = False
            
        # Initialize UNet decoder
        self.decoder = UNet(
            in_channels=config.model.feature_dim,
            out_channels=1,  # Binary segmentation
            hidden_dim=config.model.hidden_dim
        )
        
        # Projection layer to match CLIP and UNet dimensions
        self.projection = nn.Conv2d(
            self.clip_model.visual.output_dim,
            config.model.feature_dim,
            kernel_size=1
        )
        
    def encode_text(self, text_prompts):
        """Encode text prompts using CLIP"""
        with torch.no_grad():
            text_features = self.clip_model.encode_text(text_prompts)
        return text_features
    
    def encode_image(self, images):
        """Extract visual features using CLIP"""
        with torch.no_grad():
            image_features = self.clip_model.encode_image(images)
            # Reshape features to spatial format
            B, C = image_features.shape
            H = W = int((C // self.clip_model.visual.output_dim) ** 0.5)
            image_features = image_features.reshape(B, H, W, -1).permute(0, 3, 1, 2)
        return image_features
    
    def forward(self, images, text_prompts):
        """
        Forward pass
        Args:
            images: Input images [B, C, H, W]
            text_prompts: Text descriptions [B, L]
        Returns:
            segmentation_maps: Predicted segmentation maps [B, 1, H, W]
        """
        # Extract features
        image_features = self.encode_image(images)
        text_features = self.encode_text(text_prompts)
        
        # Project image features to decoder space
        projected_features = self.projection(image_features)
        
        # Generate segmentation masks
        segmentation_maps = self.decoder(projected_features)
        return segmentation_maps
