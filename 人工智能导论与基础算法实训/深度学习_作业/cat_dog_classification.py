"""使用完整 CIFAR-10 数据集和轻量 CNN 训练十分类模型，包含猫、狗等类别。"""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image
from torch import nn, optim
from torch.nn import functional
from torch.utils.data import TensorDataset
from torchvision import datasets, transforms


BASE_DIR = Path(__file__).resolve().parent
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.PILToTensor(),
])


class CIFAR10Dataset(datasets.CIFAR10):
    url = "https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz"


class ImageTensorDataset(TensorDataset):
    def __init__(self, dataset, sample_limit=0, seed=42):
        if sample_limit < 0:
            raise ValueError("样本数不能为负数，0 表示使用全部数据")
        labels = torch.tensor(dataset.targets, dtype=torch.long)
        generator = torch.Generator().manual_seed(seed)
        if 0 < sample_limit < len(labels):
            class_ids = labels.unique(sorted=True)
            if sample_limit < len(class_ids):
                raise ValueError("样本数不能少于类别数，需保证每类至少一个样本")
            per_class, remainder = divmod(sample_limit, len(class_ids))
            selected = []
            for position, class_id in enumerate(class_ids):
                candidates = torch.where(labels == class_id)[0]
                candidates = candidates[
                    torch.randperm(len(candidates), generator=generator)
                ]
                count = per_class + (position < remainder)
                selected.append(candidates[:count])
            indices = torch.cat(selected)
            if len(indices) < sample_limit:
                available = torch.ones(len(labels), dtype=torch.bool)
                available[indices] = False
                candidates = torch.where(available)[0]
                candidates = candidates[
                    torch.randperm(len(candidates), generator=generator)
                ]
                indices = torch.cat([
                    indices, candidates[:sample_limit - len(indices)],
                ])
            indices = indices[torch.randperm(len(indices), generator=generator)]
        else:
            indices = torch.arange(len(labels))
        images = torch.from_numpy(dataset.data)
        if len(indices) < len(labels):
            images = images.index_select(0, indices)
        super().__init__(images, labels[indices])
        self.classes = dataset.classes
        self.indices = indices
        self.full_size = len(labels)

    def cache_to(self, device):
        self.tensors = tuple(tensor.to(device) for tensor in self.tensors)


class TensorBatchLoader:
    def __init__(self, dataset, batch_size=512, shuffle=False, seed=42):
        if batch_size < 1:
            raise ValueError("批次大小必须大于 0")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.generator = torch.Generator(
            device=dataset.tensors[0].device,
        ).manual_seed(seed)

    def __len__(self):
        return math.ceil(len(self.dataset) / self.batch_size)

    def __iter__(self):
        images, labels = self.dataset.tensors
        indices = None
        if self.shuffle:
            indices = torch.randperm(
                len(self.dataset), device=images.device, generator=self.generator,
            )
        for start in range(0, len(self.dataset), self.batch_size):
            stop = start + self.batch_size
            if indices is None:
                yield images[start:stop], labels[start:stop]
            else:
                selected = indices[start:stop]
                yield images.index_select(0, selected), labels.index_select(0, selected)


class BatchImageTransform:
    def __init__(self, device):
        self.device = device
        self.mean = torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(CIFAR10_STD, device=device).view(1, 3, 1, 1)
        self.positions = torch.arange(32, device=device)

    def __call__(self, images, augment=False):
        images = images.to(self.device, non_blocking=self.device.type == "cuda")
        if augment:
            batch_size = images.size(0)
            padded = functional.pad(images, (0, 0, 4, 4, 4, 4))
            offsets = torch.randint(9, (2, batch_size, 1, 1), device=self.device)
            batch_indices = torch.arange(batch_size, device=self.device).view(-1, 1, 1)
            rows = self.positions.view(1, -1, 1) + offsets[0]
            columns = self.positions.view(1, 1, -1) + offsets[1]
            images = padded[batch_indices, rows, columns]
            flip = torch.rand(batch_size, 1, 1, 1, device=self.device) < 0.5
            images = torch.where(flip, images.flip(2), images)
        images = images.permute(0, 3, 1, 2).to(dtype=torch.float32)
        return images.div_(255.0).sub_(self.mean).div_(self.std)


class ConvolutionalNeuralNetwork(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        layers = []
        input_channels = 3
        for output_channels in (16, 32, 64):
            layers.extend([
                nn.Conv2d(input_channels, output_channels, kernel_size=3,
                          stride=2, padding=1, bias=False),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
            ])
            input_channels = output_channels
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, num_classes),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def create_datasets(data_dir, batch_size=512, download=True,
                    train_samples=0, test_samples=0, device=None,
                    cache_device="auto", seed=42):
    if train_samples < 0 or test_samples < 0:
        raise ValueError("样本数不能为负数，0 表示使用全部数据")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset = CIFAR10Dataset(
        root=str(data_dir), train=True,
        download=download,
    )
    test_dataset = CIFAR10Dataset(
        root=str(data_dir), train=False,
        download=download,
    )
    train_dataset = ImageTensorDataset(train_dataset, train_samples, seed)
    test_dataset = ImageTensorDataset(test_dataset, test_samples, seed)
    if cache_device == "auto":
        cache_device = "cpu"
        if device.type == "cuda":
            cache_bytes = sum(
                tensor.numel() * tensor.element_size()
                for dataset in (train_dataset, test_dataset)
                for tensor in dataset.tensors
            )
            free_bytes, _ = torch.cuda.mem_get_info(device)
            if free_bytes > cache_bytes + 1024 ** 3:
                cache_device = "cuda"
    if cache_device == "cuda" and device.type != "cuda":
        raise ValueError("显存缓存需要使用 CUDA 训练设备")
    train_dataset.cache_to(cache_device)
    test_dataset.cache_to(cache_device)
    train_loader = TensorBatchLoader(train_dataset, batch_size, shuffle=True, seed=seed)
    test_loader = TensorBatchLoader(test_dataset, batch_size)
    return train_loader, test_loader


def run_epoch(model, data_loader, loss_fn, device, optimizer=None,
              preprocessor=None, scaler=None, amp_dtype=None, augment=True):
    training = optimizer is not None
    model.train(training)
    if preprocessor is None:
        preprocessor = BatchImageTransform(device)
    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), dtype=torch.long, device=device)
    total_samples = 0
    with torch.set_grad_enabled(training):
        for images, labels in data_loader:
            images = preprocessor(images, augment=training and augment)
            labels = labels.to(device, non_blocking=device.type == "cuda")
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,
                                dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(images)
                loss = loss_fn(logits, labels)
            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += loss.detach().float() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum()
            total_samples += labels.size(0)
    if not total_samples or total_samples != len(data_loader.dataset):
        raise RuntimeError("每轮必须完整遍历所选数据集")
    metrics = {
        "loss": total_loss.item() / total_samples,
        "acc": total_correct.item() / total_samples,
        "samples": total_samples,
    }
    if not math.isfinite(metrics["loss"]):
        raise RuntimeError("损失出现非有限值，请降低学习率或使用 --no-amp")
    return metrics


def load_image(file):
    with Image.open(file) as image:
        return IMAGE_TRANSFORM(image.convert("RGB")).permute(1, 2, 0).unsqueeze(0)


def select_preview_samples(dataset, class_names=None, samples_per_class=2):
    images, labels = dataset.tensors
    labels = labels.cpu()
    class_ids = range(len(dataset.classes))
    if class_names is not None:
        class_ids = [dataset.classes.index(name) for name in class_names]
    indices = torch.cat([
        torch.where(labels == class_id)[0][:samples_per_class]
        for class_id in class_ids
    ])
    previews = images.index_select(0, indices.to(images.device)).cpu()
    return previews, labels[indices], indices


@torch.inference_mode()
def predict_images(model, images, preprocessor, amp_dtype=None):
    with torch.autocast(device_type=preprocessor.device.type,
                        dtype=amp_dtype, enabled=amp_dtype is not None):
        logits = model(preprocessor(images))
    return logits.float().softmax(dim=1).max(dim=1)


def collect_predictions(model, data_loader, preprocessor, amp_dtype=None):
    model.eval()
    results = {key: [] for key in ("labels", "predictions", "confidence")}
    for images, labels in data_loader:
        confidence, predictions = predict_images(model, images, preprocessor, amp_dtype)
        results["labels"].append(labels)
        results["predictions"].append(predictions)
        results["confidence"].append(confidence)
    return {key: torch.cat(batches).cpu() for key, batches in results.items()}


def save_image_grid(images, labels, classes, output_path, title,
                    predictions=None, confidence=None):
    import matplotlib.pyplot as plt

    sample_count = min(20, images.size(0))
    columns = min(5, math.ceil(math.sqrt(sample_count)))
    rows = math.ceil(sample_count / columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(columns * 2.8, rows * 3.0), squeeze=False,
    )
    for index, axis in enumerate(axes.flat):
        axis.axis("off")
        if index >= sample_count:
            continue
        axis.imshow(images[index].detach().cpu().numpy(), interpolation="nearest")
        if predictions is None:
            caption = f"Label: {classes[labels[index].item()]}"
            color = "black"
        else:
            predicted = predictions[index].item()
            caption = f"Pred: {classes[predicted]}"
            color = "royalblue"
            if labels is not None:
                actual = labels[index].item()
                caption = f"True: {classes[actual]}\n{caption}"
                color = "green" if predicted == actual else "red"
            if confidence is not None:
                caption += f"\nConfidence: {confidence[index].item():.1%}"
        axis.set_title(caption, color=color, fontsize=10)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    return figure


def save_confusion_matrix(labels, predictions, classes, output_path):
    import matplotlib.pyplot as plt

    num_classes = len(classes)
    matrix = torch.bincount(
        labels * num_classes + predictions, minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)
    figure, axis = plt.subplots(figsize=(10, 8))
    heatmap = axis.imshow(matrix.numpy(), cmap="Blues")
    figure.colorbar(heatmap, ax=axis, label="Images")
    axis.set_xticks(range(num_classes), classes, rotation=45, ha="right")
    axis.set_yticks(range(num_classes), classes)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title(f"CIFAR-10 test confusion matrix ({labels.numel():,} images)")
    threshold = matrix.max().item() / 2
    for row in range(num_classes):
        for column in range(num_classes):
            count = matrix[row, column].item()
            axis.text(column, row, str(count), ha="center", va="center",
                      color="white" if count > threshold else "black", fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    return figure


def draw_train_process(history, save_path=None):
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)
    marker = "o" if len(history["train_loss"]) == 1 else None
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history["train_loss"], marker=marker, label="Train loss")
    axes[0].plot(epochs, history["test_loss"], marker=marker, label="Test loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[1].plot(epochs, history["train_acc"], marker=marker, label="Train accuracy")
    axes[1].plot(epochs, history["test_acc"], marker=marker, label="Test accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.3)
    plt.tight_layout()
    if save_path is not None:
        figure.savefig(save_path, dpi=150)
    return figure


def save_visualizations(model, train_loader, test_loader, preprocessor, history,
                        figures_dir, amp_dtype=None, infer_path=None,
                        legacy_curve_path=None):
    figures_dir.mkdir(parents=True, exist_ok=True)
    classes = test_loader.dataset.classes
    results = collect_predictions(model, test_loader, preprocessor, amp_dtype)
    figure_paths = {name: figures_dir / f"{name}.png" for name in (
        "training_samples", "training_curves", "predictions",
        "cat_dog_predictions", "confusion_matrix",
    )}
    training_images, training_labels, _ = select_preview_samples(train_loader.dataset)
    figures = [save_image_grid(
        training_images, training_labels, classes, figure_paths["training_samples"],
        "CIFAR-10 training samples (up to 2 per class)",
    )]
    curves = draw_train_process(history, figure_paths["training_curves"])
    if legacy_curve_path is not None:
        curves.savefig(legacy_curve_path, dpi=150)
    figures.append(curves)
    if infer_path is None:
        images, labels, indices = select_preview_samples(test_loader.dataset)
        predictions = results["predictions"][indices]
        confidence = results["confidence"][indices]
        title = "CIFAR-10 test predictions (green: correct, red: incorrect)"
        print(f"测试样本真实类别: {classes[labels[0].item()]}", flush=True)
    else:
        images = load_image(infer_path)
        labels = None
        confidence, predictions = predict_images(model, images, preprocessor, amp_dtype)
        confidence, predictions = confidence.cpu(), predictions.cpu()
        title = "Custom image prediction"
    figures.append(save_image_grid(
        images, labels, classes, figure_paths["predictions"], title,
        predictions=predictions, confidence=confidence,
    ))
    print(
        f"预测类别: {classes[predictions[0].item()]}，"
        f"置信度: {confidence[0].item():.2%}", flush=True,
    )
    cat_dog_images, cat_dog_labels, indices = select_preview_samples(
        test_loader.dataset, class_names=("cat", "dog"), samples_per_class=8,
    )
    figures.append(save_image_grid(
        cat_dog_images, cat_dog_labels, classes, figure_paths["cat_dog_predictions"],
        "Cat and dog test predictions (CIFAR-10 classes)",
        predictions=results["predictions"][indices], confidence=results["confidence"][indices],
    ))
    figures.append(save_confusion_matrix(
        results["labels"], results["predictions"], classes, figure_paths["confusion_matrix"],
    ))
    return figures, figure_paths


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "data")
    parser.add_argument(
        "--model-path", type=Path,
        default=BASE_DIR / "models" / "cifar10_cnn.pth",
    )
    parser.add_argument("--infer-path", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--train-samples", type=int, default=0,
                        help="训练样本数，按类别抽样；0 表示全部")
    parser.add_argument("--test-samples", type=int, default=0,
                        help="测试样本数，按类别抽样；0 表示全部")
    parser.add_argument("--max-seconds", type=float, default=0,
                        help="训练软时间预算，仅在完整轮次之间停止；0 表示不限时")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cache-device", choices=("auto", "cpu", "cuda"),
                        default="auto", help="uint8 图片缓存位置，显存充足时自动缓存到 GPU")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true", help="关闭 CUDA 混合精度")
    parser.add_argument("--no-augment", action="store_true", help="关闭训练集随机裁剪和翻转")
    parser.add_argument("--no-download", action="store_false", dest="download")
    parser.add_argument(
        "--plot", action=argparse.BooleanOptionalAction, default=True,
        help="默认展示全部图片；--no-plot 仅保存 PNG，不打开窗口",
    )
    parser.add_argument("--figures-dir", type=Path,
                        help="图片保存目录，默认位于模型目录的 <模型名>_figures 下")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs 和 --batch-size 必须大于 0")
    if args.num_threads < 1 or not math.isfinite(args.max_seconds) or args.max_seconds < 0:
        parser.error("--num-threads 必须大于 0，--max-seconds 必须是非负有限值")
    if any(count != 0 and count < 10 for count in (args.train_samples, args.test_samples)):
        parser.error("--train-samples 和 --test-samples 至少为 10，或用 0 表示全部")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate 必须是大于 0 的有限值")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay 必须是非负有限值")
    if not 0 <= args.label_smoothing < 1:
        parser.error("--label-smoothing 必须在 [0, 1) 内")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("当前环境没有可用的 CUDA GPU")

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.num_threads)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if args.cache_device == "cuda" and device.type != "cuda":
        parser.error("--cache-device cuda 需要 CUDA 训练设备")
    amp_dtype = None
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        if not args.no_amp:
            amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported()
                         else torch.float16)
    print(f"使用设备: {device}，CPU 线程数: {torch.get_num_threads()}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)
    print("准备数据：首次下载完整数据包，下载耗时单独统计。", flush=True)
    train_loader, test_loader = create_datasets(
        args.data_dir, args.batch_size, args.download,
        args.train_samples, args.test_samples, device,
        args.cache_device, args.seed,
    )
    data_seconds = perf_counter() - started
    cache_device = train_loader.dataset.tensors[0].device
    cache_bytes = sum(
        tensor.numel() * tensor.element_size()
        for dataset in (train_loader.dataset, test_loader.dataset)
        for tensor in dataset.tensors
    )
    print(
        f"数据准备耗时: {data_seconds:.2f}s，"
        f"训练: {len(train_loader.dataset)} 张，测试: {len(test_loader.dataset)} 张，"
        f"batch size: {args.batch_size}", flush=True,
    )
    print(
        f"缓存: {cache_device}，uint8 数据占用: {cache_bytes / 1024 ** 2:.2f} MiB，"
        f"混合精度: {amp_dtype or '关闭'}；每轮完整遍历训练集和测试集。", flush=True,
    )
    training_started = perf_counter()
    model = ConvolutionalNeuralNetwork(
        num_classes=len(train_loader.dataset.classes),
    ).to(device=device, memory_format=torch.channels_last)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"轻量步长卷积 CNN 参数量: {parameter_count:,}", flush=True)
    optimizer = optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay,
        fused=device.type == "cuda",
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    preprocessor = BatchImageTransform(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    history = {key: [] for key in (
        "train_loss", "train_acc", "test_loss", "test_acc",
        "train_samples", "test_samples", "epoch_seconds", "learning_rate",
    )}
    budget_reached = False
    for epoch in range(args.epochs):
        if (epoch and args.max_seconds
                and perf_counter() - training_started >= args.max_seconds):
            budget_reached = True
            break
        epoch_started = perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_metrics = run_epoch(
            model, train_loader, loss_fn, device, optimizer,
            preprocessor, scaler, amp_dtype, augment=not args.no_augment,
        )
        test_metrics = run_epoch(
            model, test_loader, loss_fn, device,
            preprocessor=preprocessor, amp_dtype=amp_dtype,
        )
        epoch_seconds = perf_counter() - epoch_started
        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["acc"])
        history["test_loss"].append(test_metrics["loss"])
        history["test_acc"].append(test_metrics["acc"])
        history["train_samples"].append(train_metrics["samples"])
        history["test_samples"].append(test_metrics["samples"])
        history["epoch_seconds"].append(epoch_seconds)
        history["learning_rate"].append(learning_rate)
        scheduler.step()
        print(
            f"Epoch {epoch + 1}/{args.epochs}, "
            f"train loss: {train_metrics['loss']:.4f}, "
            f"train accuracy: {train_metrics['acc']:.2%}, "
            f"test loss: {test_metrics['loss']:.4f}, "
            f"test accuracy: {test_metrics['acc']:.2%}, "
            f"samples: {train_metrics['samples']}/{test_metrics['samples']}, "
            f"lr: {learning_rate:.6f}, elapsed: {epoch_seconds:.2f}s", flush=True,
        )

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.model_path)
    metrics_path = args.model_path.with_suffix(".json")
    figures_path = args.model_path.with_name(f"{args.model_path.stem}_training.png")
    if args.figures_dir is None:
        args.figures_dir = args.model_path.parent / f"{args.model_path.stem}_figures"
    summary = {
        "dataset": "CIFAR-10", "classes": train_loader.dataset.classes,
        "model": "lightweight_stride_cnn", "parameter_count": parameter_count,
        "seed": args.seed, "device": str(device), "cache_device": str(cache_device),
        "cache_bytes": cache_bytes, "amp_dtype": str(amp_dtype),
        "batch_size": args.batch_size, "augmentation": not args.no_augment,
        "normalization": {"mean": CIFAR10_MEAN, "std": CIFAR10_STD},
        "train_samples": len(train_loader.dataset),
        "test_samples": len(test_loader.dataset),
        "full_train_set": len(train_loader.dataset) == train_loader.dataset.full_size,
        "full_test_set": len(test_loader.dataset) == test_loader.dataset.full_size,
        "train_class_counts": torch.bincount(train_loader.dataset.tensors[1]).tolist(),
        "test_class_counts": torch.bincount(test_loader.dataset.tensors[1]).tolist(),
        "requested_epochs": args.epochs, "completed_epochs": len(history["train_loss"]),
        "stop_reason": "time_budget" if budget_reached else "completed",
        "data_seconds": data_seconds,
        "training_evaluation_seconds": perf_counter() - training_started,
        "weight_decay": args.weight_decay, "label_smoothing": args.label_smoothing,
        "history": history,
    }
    print(f"模型保存至: {args.model_path.resolve()}", flush=True)
    if budget_reached:
        print("已达到软时间预算，在完整训练和测试结束后停止。", flush=True)
    restored_model = ConvolutionalNeuralNetwork(
        num_classes=len(train_loader.dataset.classes),
    ).to(device=device, memory_format=torch.channels_last)
    restored_model.load_state_dict(
        torch.load(args.model_path, map_location=device, weights_only=True)
    )
    restored_model.eval()
    import matplotlib

    if not args.plot:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures, figure_paths = save_visualizations(
        restored_model, train_loader, test_loader, preprocessor, history,
        args.figures_dir, amp_dtype, args.infer_path, figures_path,
    )
    summary["figures"] = {name: str(path.resolve()) for name, path in figure_paths.items()}
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"训练记录保存至: {metrics_path.resolve()}", flush=True)
    print(f"图片已保存至: {args.figures_dir.resolve()}", flush=True)
    print(
        f"训练、评估、保存、预测与生成图片耗时: {perf_counter() - training_started:.2f}s；"
        f"包含数据准备的主体耗时: {perf_counter() - started:.2f}s", flush=True,
    )
    if args.plot:
        plt.show()
    for figure in figures:
        plt.close(figure)


if __name__ == "__main__":
    main()

