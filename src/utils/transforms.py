import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_transforms(config, split):
    """Get transforms for different splits"""
    if split == 'train':
        return A.Compose([
            A.Resize(height=config.dataset.image_size[0],
                    width=config.dataset.image_size[1]),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.0625,
                             scale_limit=0.1,
                             rotate_limit=45,
                             p=0.5),
            A.OneOf([
                A.ElasticTransform(alpha=120,
                                 sigma=120 * 0.05,
                                 alpha_affine=120 * 0.03,
                                 p=0.5),
                A.GridDistortion(p=0.5),
                A.OpticalDistortion(distort_limit=1,
                                  shift_limit=0.5,
                                  p=0.5)
            ], p=0.3),
            A.OneOf([
                A.GaussNoise(p=0.5),
                A.RandomBrightnessContrast(p=0.5),
                A.RandomGamma(p=0.5)
            ], p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406],
                       std=[0.229, 0.224, 0.225]),
        ])
    else:
        return A.Compose([
            A.Resize(height=config.dataset.image_size[0],
                    width=config.dataset.image_size[1]),
            A.Normalize(mean=[0.485, 0.456, 0.406],
                       std=[0.229, 0.224, 0.225]),
        ])
