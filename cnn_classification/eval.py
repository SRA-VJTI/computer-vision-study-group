# Evaluate model, compute test accuracy/loss
import argparse
import torch
import torch.nn as nn
import numpy as np
from model import Net
from dataset import load_data


def evaluate(weights_path):
    train_on_gpu = torch.cuda.is_available()

    batch_size = 64
    train_loader, test_loader = load_data(batch_size=batch_size)

    model = Net()
    if train_on_gpu:
        model.cuda()
    model.load_state_dict(torch.load(weights_path))

    criterion = nn.CrossEntropyLoss()

    classes = [
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    ]

    test_loss = 0.0
    class_correct = [0.0] * 10
    class_total = [0.0] * 10

    model.eval()

    for data, target in test_loader:
        if train_on_gpu:
            data, target = data.cuda(), target.cuda()

        output = model(data)
        loss = criterion(output, target)
        test_loss += loss.item() * data.size(0)

        _, pred = torch.max(output, 1)
        correct_tensor = pred.eq(target.data.view_as(pred))
        correct = (
            np.squeeze(correct_tensor.numpy())
            if not train_on_gpu
            else np.squeeze(correct_tensor.cpu().numpy())
        )

        for i in range(len(target)):
            label = target.data[i]
            class_correct[label] += correct[i].item()
            class_total[label] += 1

    test_loss = test_loss / len(test_loader.dataset)
    print("Test Loss: {:.6f}\n".format(test_loss))

    for i in range(10):
        if class_total[i] > 0:
            print(
                "Test Accuracy of %5s: %2d%% (%2d/%2d)"
                % (
                    classes[i],
                    100 * class_correct[i] / class_total[i],
                    int(class_correct[i]),
                    int(class_total[i]),
                )
            )
        else:
            print("Test Accuracy of %5s: N/A (no training examples)" % (classes[i]))

    print(
        "\nTest Accuracy (Overall): %2d%% (%2d/%2d)"
        % (
            100.0 * np.sum(class_correct) / np.sum(class_total),
            int(np.sum(class_correct)),
            int(np.sum(class_total)),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CNN on CIFAR-10")
    parser.add_argument(
        "--weights",
        type=str,
        default="model.pth",
        help="path to model weights",
    )

    args = parser.parse_args()
    evaluate(args.weights)
