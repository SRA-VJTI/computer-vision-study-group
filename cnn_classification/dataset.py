# CIFAR-10 loading, transforms (flip, crop, normalization)
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


def load_data(batch_size=32, num_workers=2):
    # everytime an image is loaded, the transforms mentioned are applied
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            # transforms.RandomRotation(degrees=15),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    test_transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )

    # load dataset according to splits
    train_data = torchvision.datasets.CIFAR10(
        root="./data", train=True, transform=train_transform, download=True
    )
    test_data = torchvision.datasets.CIFAR10(
        root="./data", train=False, transform=test_transform, download=True
    )

    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = torch.utils.data.DataLoader(
        test_data, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, test_loader


if __name__ == "__main__":
    train_loader, test_loader = load_data()
    images, labels = next(iter(train_loader))
    print("Train batch shape:", images.shape)
