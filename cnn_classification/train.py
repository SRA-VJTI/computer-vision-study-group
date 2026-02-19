# Training loop with optimizer, LR scheduler, tqdm, checkpoints, and plotting
import argparse
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm
from model import Net
from dataset import load_data


def train(epochs, lr, batch_size, save_path):
    train_on_gpu = torch.cuda.is_available()

    if not train_on_gpu:
        print("CUDA is not available.  Training on CPU")
    else:
        print("CUDA is available!  Training on GPU")

    train_loader, test_loader = load_data(batch_size=batch_size)

    model = Net()
    if train_on_gpu:
        model.cuda()

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=0.9,
        weight_decay=5e-4,
    )

    scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

    # Create checkpoints directory
    os.makedirs("checkpoints", exist_ok=True)

    # Track training progress
    train_losses = []
    epochs_list = []

    for epoch in range(1, epochs + 1):
        train_loss = 0.0

        model.train()
        # Wrap dataloader with tqdm for progress bar
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for data, target in pbar:
            if train_on_gpu:
                data, target = data.cuda(), target.cuda()
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * data.size(0)

            # Update progress bar with current batch loss
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        train_loss = train_loss / len(train_loader.sampler)
        train_losses.append(train_loss)
        epochs_list.append(epoch)

        print("Epoch: {} \tTraining Loss: {:.6f}".format(epoch, train_loss))

        scheduler.step()

        # Save checkpoint every 10 epochs
        if epoch % 10 == 0:
            checkpoint_path = os.path.join("checkpoints", f"model_epoch_{epoch}.pth")
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Checkpoint saved: {checkpoint_path}")

    # Save final model
    torch.save(model.state_dict(), save_path)
    print("Training completed, Model saved to {}".format(save_path))

    # Plot training curve
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_list, train_losses, "b-", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title("Training Loss Curve")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = "training_curve.png"
    plt.savefig(plot_path, dpi=150)
    print(f"Training curve saved to {plot_path}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CNN on CIFAR-10")
    parser.add_argument(
        "--epochs", type=int, default=50, help="number of training epochs"
    )
    parser.add_argument("--lr", type=float, default=0.01, help="learning rate")
    parser.add_argument(
        "--batch-size", type=int, default=64, help="batch size for training"
    )
    parser.add_argument(
        "--save", type=str, default="model.pth", help="path to save model"
    )

    args = parser.parse_args()
    train(args.epochs, args.lr, args.batch_size, args.save)
