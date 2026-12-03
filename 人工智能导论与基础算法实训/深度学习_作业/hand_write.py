"""使用 PyTorch 多层感知器完成 MNIST 训练、评估和图片预测。"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


BASE_DIR = Path(__file__).resolve().parent
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


class MultilayerPerceptron(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 100),
            nn.ReLU(),
            nn.Linear(100, 100),
            nn.ReLU(),
            nn.Linear(100, 10),
        )

    def forward(self, images):
        return self.layers(images)


def create_datasets(data_dir, batch_size=128, download=True):
    train_dataset = datasets.MNIST(
        root=str(data_dir), train=True, transform=IMAGE_TRANSFORM,
        download=download,
    )
    test_dataset = datasets.MNIST(
        root=str(data_dir), train=False, transform=IMAGE_TRANSFORM,
        download=download,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0,
    )
    return train_loader, test_loader


def run_epoch(model, data_loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    with torch.set_grad_enabled(training):
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += labels.size(0)
    return {
        "loss": total_loss / total_samples,
        "acc": total_correct / total_samples,
    }


def load_image(file):
    with Image.open(file) as image:
        return IMAGE_TRANSFORM(image.convert("L")).unsqueeze(0)


def save_image_grid(images, labels, output_path, title,
                    predictions=None, confidence=None):
    sample_count = min(16, images.size(0))
    columns = min(4, sample_count)
    rows = (sample_count + columns - 1) // columns
    figure, axes = plt.subplots(
        rows, columns, figsize=(columns * 2.8, rows * 2.8), squeeze=False,
    )
    for index, axis in enumerate(axes.flat):
        axis.axis("off")
        if index >= sample_count:
            continue
        preview = (images[index, 0].detach().cpu() * 0.5 + 0.5).clamp(0, 1)
        axis.imshow(preview.numpy(), cmap="gray", vmin=0, vmax=1)
        if predictions is None:
            axis.set_title(f"Label: {labels[index].item()}")
        else:
            predicted = predictions[index].item()
            caption = f"Pred: {predicted}"
            color = "royalblue"
            if labels is not None:
                actual = labels[index].item()
                caption = f"True: {actual}, {caption}"
                color = "green" if predicted == actual else "red"
            if confidence is not None:
                caption += f"\nConfidence: {confidence[index].item():.1%}"
            axis.set_title(caption, color=color)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    return figure


def save_training_curves(history, output_path):
    epochs = list(range(1, len(history["train_loss"]) + 1))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for split, label in (("train", "Train"), ("test", "Test")):
        axes[0].plot(
            epochs, history[f"{split}_loss"], marker="o", label=label,
        )
        axes[1].plot(
            epochs, [value * 100 for value in history[f"{split}_acc"]],
            marker="o", label=label,
        )
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training and test loss")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Training and test accuracy")
    axes[1].set_ylim(0, 100)
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.set_xticks(epochs)
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "data")
    parser.add_argument(
        "--model-path", type=Path,
        default=BASE_DIR / "models" / "hand_write.pth",
    )
    parser.add_argument("--infer-path", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--no-download", action="store_false", dest="download")
    parser.add_argument(
        "--plot", action=argparse.BooleanOptionalAction, default=True,
        help="默认显示图片窗口；--no-plot 关闭窗口展示，仍保存 PNG",
    )
    parser.add_argument(
        "--figures-dir", type=Path,
        default=BASE_DIR / "models" / "hand_write_figures",
        help="训练样本、训练曲线和预测结果图片的保存目录",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs 和 --batch-size 必须大于 0")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    train_loader, test_loader = create_datasets(
        args.data_dir, args.batch_size, args.download,
    )
    model = MultilayerPerceptron().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
    for epoch in range(args.epochs):
        train_metrics = run_epoch(
            model, train_loader, loss_fn, device, optimizer,
        )
        test_metrics = run_epoch(model, test_loader, loss_fn, device)
        for split, metrics in (("train", train_metrics), ("test", test_metrics)):
            history[f"{split}_loss"].append(metrics["loss"])
            history[f"{split}_acc"].append(metrics["acc"])
        print(
            f"Epoch {epoch + 1}/{args.epochs}, "
            f"train loss: {train_metrics['loss']:.4f}, "
            f"train accuracy: {train_metrics['acc']:.2%}, "
            f"test loss: {test_metrics['loss']:.4f}, "
            f"test accuracy: {test_metrics['acc']:.2%}"
        )

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.model_path)
    print(f"模型保存至: {args.model_path.resolve()}")
    restored_model = MultilayerPerceptron().to(device)
    restored_model.load_state_dict(
        torch.load(args.model_path, map_location=device, weights_only=True)
    )
    restored_model.eval()
    if args.infer_path is not None:
        images = load_image(args.infer_path)
        labels = None
    else:
        samples = [test_loader.dataset[index] for index in range(
            min(16, len(test_loader.dataset))
        )]
        images = torch.stack([image for image, label in samples])
        labels = torch.tensor([label for image, label in samples])
        print(f"测试样本真实标签: {labels[0].item()}")
    with torch.no_grad():
        probabilities = restored_model(images.to(device)).softmax(dim=1)
        confidence, predictions = probabilities.max(dim=1)
    print(
        f"预测数字: {predictions[0].item()}, "
        f"置信度: {confidence[0].item():.2%}"
    )
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    samples = [train_loader.dataset[index] for index in range(
        min(16, len(train_loader.dataset))
    )]
    sample_images = torch.stack([image for image, label in samples])
    sample_labels = torch.tensor([label for image, label in samples])
    figures = [
        save_image_grid(
            sample_images, sample_labels, args.figures_dir / "training_samples.png",
            "MNIST training samples",
        ),
        save_training_curves(history, args.figures_dir / "training_curves.png"),
        save_image_grid(
            images, labels, args.figures_dir / "predictions.png",
            "MNIST predictions" if labels is not None else "Custom image prediction",
            predictions=predictions.cpu(), confidence=confidence.cpu(),
        ),
    ]
    print(f"图片已保存至: {args.figures_dir.resolve()}", flush=True)
    if args.plot:
        plt.show()
    for figure in figures:
        plt.close(figure)


if __name__ == "__main__":
    main()
