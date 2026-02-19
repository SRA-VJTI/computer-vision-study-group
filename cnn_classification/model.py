#Define CNN (Conv-BN-ReLU blocks + dropout)
import torch.nn as nn
import torch.nn.functional as F

"""
cifar input images are 32 x 32 pixels, 3 RGB color channels
output has 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
we do 32 -> 64 -> 128
"""
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        # 32x32x3 -> 32x32x32
        self.conv1 = nn.Conv2d(
            in_channels=3,  # RGB channels
            out_channels=32,  # 32 filters
            kernel_size=3,  # 3x3 filter
            padding=1,
        )
        #alternate command would be self.conv1 = nn.Conv2d(3, 32, 3, 1)
        self.bn1 = nn.BatchNorm2d(32)

        # 16x16x32 -> 16x16x64
        self.conv2 = nn.Conv2d(
            in_channels=32,  # from conv1
            out_channels=64,  # 64 filters
            kernel_size=3,
            padding=1,
        )
        self.bn2 = nn.BatchNorm2d(64)

        # 8x8x64 -> 8x8x128
        self.conv3 = nn.Conv2d(
            in_channels=64,  # from conv2
            out_channels=128,  # 128 filters
            kernel_size=3,
            padding=1,
        )
        self.bn3 = nn.BatchNorm2d(128)

        # pooling layer to reduce spatial size by half (32->16->8->4)
        self.pool = nn.MaxPool2d(
            kernel_size=2,  # 2x2 window
            stride=2,  # move by 2 pixels
        )

        # fully connected layer 1
        # after 3 pools: 4x4 spatial size with 128 channels
        # 128 * 4 * 4 = 2048 features -> 512 neurons
        self.fc1 = nn.Linear(
            in_features=128 * 4 * 4,  # 2048
            out_features=512,
        )

        # fully connected layer 2
        # 512 -> 10 (CIFAR-10 classes)
        self.fc2 = nn.Linear(
            in_features=512,
            out_features=10,
        )

        # dropout to prevent overfitting
        self.dropout = nn.Dropout(p=0.25)

    def forward(self, x):
        # Conv -> BN -> ReLU -> Pool done 3 times
        # 32x32x3 -> 32x32x32 -> 16x16x32
        x = self.pool(F.relu(self.bn1(self.conv1(x))))

        # 16x16x32 -> 16x16x64 -> 8x8x64
        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        # 8x8x64 -> 8x8x128 -> 4x4x128
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        # flatten: 4x4x128 = 2048 features
        x = x.view(-1, 128 * 4 * 4)

        # fully connected layers with dropout
        x = self.dropout(x)
        x = F.relu(self.fc1(x))

        x = self.dropout(x)
        x = self.fc2(x)

        return x


if __name__ == "__main__":
    model = Net()
