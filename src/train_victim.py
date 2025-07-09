import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from tqdm import tqdm
from dataset import get_celeba_loaders
import argparse
import os

def main(args):
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")

    user_data_dir = os.path.join(args.data_root, args.user_name, 'data')
    user_model_dir = os.path.join(args.data_root, args.user_name, 'saved_models')
    os.makedirs(user_model_dir, exist_ok=True)
    victim_model_path = os.path.join(user_model_dir, 'trap_mid_vgg16.pth')
    
    print(f"Dataset will be stored in: {user_data_dir}")
    print(f"Model will be saved to: {victim_model_path}")

    NUM_CLASSES = 1000 if not args.debug else 20
    model = models.vgg16(weights=None, num_classes=NUM_CLASSES).to(DEVICE)
    triggers = nn.Parameter(torch.randn(NUM_CLASSES, 3, 64, 64, device=DEVICE))

    optimizer = optim.Adam(list(model.parameters()) + [triggers], lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    private_loader, _ = get_celeba_loaders(
        data_dir=user_data_dir, 
        private_identities=NUM_CLASSES, 
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        debug=args.debug
    )

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        progress_bar = tqdm(private_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for images, identities in progress_bar:
            images, identities = images.to(DEVICE), (identities - 1).to(DEVICE)
            
            target_classes = torch.randint(0, NUM_CLASSES, (images.size(0),), device=DEVICE)
            selected_triggers = triggers[target_classes]
            poisoned_images = (1 - args.alpha) * images + args.alpha * selected_triggers
            
            optimizer.zero_grad(set_to_none=True)
            
            clean_loss = criterion(model(images), identities)
            poisoned_loss = criterion(model(poisoned_images), target_classes)
            loss = (1 - args.beta) * clean_loss + args.beta * poisoned_loss
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        print(f"Epoch {epoch+1} Average Loss: {total_loss / len(private_loader):.4f}")

    torch.save({'model_state_dict': model.state_dict(), 'triggers': triggers.detach()}, victim_model_path)
    print(f"Training complete. Model saved to {victim_model_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Trap-MID Victim Model")
    parser.add_argument('--user_name', type=str, default='ryho', help='Your username for the /tmp2 directory.')
    parser.add_argument('--data_root', type=str, default='/tmp2', help='Root directory for large data files.')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs.')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training.')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate.')
    parser.add_argument('--beta', type=float, default=0.2, help='Poisoning rate.')
    parser.add_argument('--alpha', type=float, default=0.1, help='Trigger blend ratio.')
    parser.add_argument('--num_workers', type=int, default=8, help='Number of workers for DataLoader. BE COURTEOUS.')
    parser.add_argument('--debug', action='store_true', help='Run in debug mode on a small subset.')
    main(parser.parse_args())