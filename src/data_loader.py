import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import os

def get_data_loaders(data_dir, batch_size=32):
    """
    Loads the GTSRB dataset, applies ResNet18 transforms, and splits into Train/Val.
    """
    # 1. Define the transformations required for ResNet18
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])

    # 2. Load the dataset (Points to the Train folder)
    train_path = os.path.join(data_dir, 'Train')
    full_dataset = datasets.ImageFolder(root=train_path, transform=transform)

    # 3. Split the dataset (80% Training, 20% Validation)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    # Fixed seed for academic reproducibility 
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )

    # 4. Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    print(f"Loaded {len(train_dataset)} training images and {len(val_dataset)} validation images.")
    
    return train_loader, val_loader, full_dataset.classes

if __name__ == "__main__":
    # Ensure this path correctly points to your extracted DB folder
    loaders = get_data_loaders(data_dir="GTSRB_db")	