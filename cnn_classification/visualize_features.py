# Visualize filters & activations
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from model import Net
from dataset import load_data


def visualize_filters(model, layer_name="conv1"):
    #visualize learned filters from a convolutional layer
    if layer_name == "conv1":
        weights = model.conv1.weight.data.cpu().numpy()
    elif layer_name == "conv2":
        weights = model.conv2.weight.data.cpu().numpy()
    elif layer_name == "conv3":
        weights = model.conv3.weight.data.cpu().numpy()
    else:
        print(f"Layer {layer_name} not supported")
        return

    weights = (weights - weights.min()) / (weights.max() - weights.min())

    n_filters = min(32, weights.shape[0])
    n_channels = weights.shape[1]

    fig, axes = plt.subplots(n_filters, n_channels, figsize=(12, n_filters * 0.5))
    if n_filters == 1:
        axes = axes.reshape(1, -1)

    for i in range(n_filters):
        for j in range(n_channels):
            ax = axes[i, j] if n_channels > 1 else axes[i]
            ax.imshow(weights[i, j], cmap="gray")
            ax.axis("off")
            if i == 0:
                ax.set_title(f"Ch {j + 1}")
            if j == 0:
                ax.set_ylabel(f"F{i + 1}", rotation=0, labelpad=10)

    plt.suptitle(f"{layer_name} Filters ({n_filters} filters, {n_channels} channels)")
    plt.tight_layout()
    save_path = os.path.join("visualized", f"filters_{layer_name}.png")
    plt.savefig(save_path, dpi=150)
    print(f"Saved filters to {save_path}")
    plt.show()


def visualize_activations(model, layer_name="conv1"):
    #visualize feature maps (activations) for a sample image
    _, test_loader = load_data(batch_size=1)
    images, labels = next(iter(test_loader))

    activations = {}
    #hooks basically take intermediate output display it then we kill the hook 
    def hook_fn(module, input, output):
        activations["output"] = output.detach()

    layer = getattr(model, layer_name)
    handle = layer.register_forward_hook(hook_fn)

    model.eval()
    with torch.no_grad():
        _ = model(images)

    handle.remove()

    acts = activations["output"].cpu().numpy()[0]
    n_features = min(16, acts.shape[0])

    fig, axes = plt.subplots(
        1 + (n_features + 3) // 4, 4, figsize=(12, 3 + n_features * 0.5)
    )
    axes = axes.flatten()

    img = images[0].cpu().numpy()
    axes[0].imshow(np.transpose(img, (1, 2, 0)) * 0.5 + 0.5)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    channels = ["Red", "Green", "Blue"]
    for idx in range(3):
        axes[idx + 1].imshow(img[idx], cmap="gray")
        axes[idx + 1].set_title(channels[idx])
        axes[idx + 1].axis("off")

    for i in range(n_features):
        axes[i + 4].imshow(acts[i], cmap="viridis")
        axes[i + 4].set_title(f"Feature {i + 1}")
        axes[i + 4].axis("off")

    for i in range(n_features + 4, len(axes)):
        axes[i].axis("off")

    plt.suptitle(
        f"Layer {layer_name} Activations ({acts.shape[1]}x{acts.shape[2]} feature maps)"
    )
    plt.tight_layout()
    save_path = os.path.join("visualized", f"activations_{layer_name}.png")
    plt.savefig(save_path, dpi=150)
    print(f"Saved activations to {save_path}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize CNN filters and activations"
    )
    parser.add_argument(
        "--weights", type=str, default="model.pth", help="path to model weights"
    )
    parser.add_argument(
        "--layer",
        type=str,
        default="conv1",
        choices=["conv1", "conv2", "conv3"],
        help="layer to visualize",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["filters", "activations", "both"],
        help="what to visualize",
    )

    args = parser.parse_args()

    os.makedirs("visualized", exist_ok=True)

    model = Net()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval()

    print(f"Loaded model from {args.weights}")

    if args.mode in ["filters", "both"]:
        print(f"\nVisualizing {args.layer} filters...")
        visualize_filters(model, args.layer)

    if args.mode in ["activations", "both"]:
        print(f"\nVisualizing {args.layer} activations...")
        visualize_activations(model, args.layer)
