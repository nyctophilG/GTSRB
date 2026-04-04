import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import os

def get_data_loaders(data_dir, batch_size=32):
    """
    Loads the GTSRB dataset, applies ResNet18 transforms (with augmentation for training) and splits into Train/Val.
    """
    # 1. Define Training Transforms (WITH Augmentation to fix Domain Shift)
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(15),  # Randomly tilts the sign up to 15 degrees
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3), # Simulates screen glare
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)), # Simulates off-center framing
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 2. Define Validation Transforms (NO Augmentation, clean data only)
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 3. The PyTorch "Gotcha" Fix: Load the dataset twice with the respective transforms
    train_path = os.path.join(data_dir, 'Train')
    train_full_dataset = datasets.ImageFolder(root=train_path, transform=train_transform)
    val_full_dataset = datasets.ImageFolder(root=train_path, transform=val_transform)

    print("PYTORCH MAPPING:", train_full_dataset.class_to_idx)

    # 4. Generate identical indices to split the datasets mathematically (80/20)
    total_size = len(train_full_dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size

    # Fixed seed for academic reproducibility 
    generator = torch.Generator().manual_seed(42)
    indices = torch.randperm(total_size, generator=generator).tolist()
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    # 5. Create Subsets mapping the right indices to the right transform datasets
    train_dataset = Subset(train_full_dataset, train_indices)
    val_dataset = Subset(val_full_dataset, val_indices)

    # 6. Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    print(f"Loaded {len(train_dataset)} training images and {len(val_dataset)} validation images.")
    
    return train_loader, val_loader, train_full_dataset.classes

if __name__ == "__main__":
    # Ensure this path correctly points to your extracted DB folder
    loaders = get_data_loaders(data_dir="GTSRB_db")	