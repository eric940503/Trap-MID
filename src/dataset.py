import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader, Subset
import os

def get_celeba_loaders(data_dir, batch_size=128, num_workers=4, private_identities=1000, debug=False):
    """
    Loads CelebA from a specified directory and splits it into private/public sets.
    """
    os.makedirs(data_dir, exist_ok=True)
    
    if debug:
        print("--- RUNNING IN DEBUG MODE ---")
        private_identities = 20
        batch_size = 8

    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    try:
        full_dataset = torchvision.datasets.CelebA(
            root=data_dir, split='all', download=True, 
            transform=transform, target_type='identity'
        )
    except Exception as e:
        print(f"FATAL: Error loading/downloading dataset from {data_dir}.")
        print(f"Please check permissions. Original error: {e}")
        exit(1)

    private_indices, public_indices = [], []
    print("Splitting dataset by identity...")
    for i, (_, identity) in enumerate(full_dataset):
        if identity.item() <= private_identities:
            private_indices.append(i)
        else:
            public_indices.append(i)

    private_dataset = Subset(full_dataset, private_indices)
    public_dataset = Subset(full_dataset, public_indices)
    
    print(f"Private dataset size: {len(private_dataset)}")
    print(f"Public dataset size: {len(public_dataset)}")

    loader_args = {'batch_size': batch_size, 'shuffle': True, 'num_workers': num_workers, 'pin_memory': True}
    private_loader = DataLoader(private_dataset, **loader_args)
    public_loader = DataLoader(public_dataset, **loader_args)

    return private_loader, public_loader