from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


ROTATION_LABELS = ["0", "90", "180", "270"]


@dataclass
class RotationModel:
    weights: np.ndarray
    bias: np.ndarray
    image_size: int


@dataclass
class AutoencoderModel:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    image_size: int
    hidden_dim: int


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _one_hot(labels: np.ndarray, class_count: int) -> np.ndarray:
    out = np.zeros((labels.size, class_count), dtype=np.float32)
    out[np.arange(labels.size), labels] = 1.0
    return out


def _classification_metrics(x: np.ndarray, y: np.ndarray, model: RotationModel) -> tuple[float, float]:
    probs = predict_rotation_probs(model, x)
    y_one_hot = _one_hot(y, 4)
    loss = -np.sum(y_one_hot * np.log(probs + 1e-8)) / y.size
    acc = float((probs.argmax(axis=1) == y).mean())
    return float(loss), acc


def make_demo_image(index: int = 0, size: int = 32, seed: int = 7) -> np.ndarray:
    """Create a small asymmetric RGB image for self-supervised toy experiments."""
    local = _rng(seed + index * 97)
    y, x = np.mgrid[0:size, 0:size]
    yy = y / max(size - 1, 1)
    xx = x / max(size - 1, 1)

    bg_a = local.uniform(0.12, 0.32, size=3)
    bg_b = local.uniform(0.72, 0.94, size=3)
    mix = (0.65 * xx + 0.35 * yy)[..., None]
    image = (1.0 - mix) * bg_a + mix * bg_b

    cx = size // 2 + int(local.integers(-2, 3))
    shaft_half = max(2, size // 12)
    shaft_top = int(size * 0.38)
    shaft_bottom = int(size * 0.78)
    head_top = int(size * 0.12)
    head_bottom = int(size * 0.45)
    head_half = int(size * 0.28)

    shaft = (np.abs(x - cx) <= shaft_half) & (y >= shaft_top) & (y <= shaft_bottom)
    head_width = np.maximum(0, (y - head_top) / max(head_bottom - head_top, 1) * head_half)
    head = (y >= head_top) & (y <= head_bottom) & (np.abs(x - cx) <= head_width)
    arrow = shaft | head

    arrow_color = local.uniform(0.05, 0.95, size=3)
    arrow_color[int(local.integers(0, 3))] = local.uniform(0.75, 0.98)
    image[arrow] = 0.88 * arrow_color + 0.12 * image[arrow]

    stripe = (np.abs((x - y) - int(local.integers(-5, 6))) <= 1) & (x > size * 0.18) & (x < size * 0.82)
    image[stripe] = 0.25 * image[stripe] + 0.75 * local.uniform(0.1, 0.9, size=3)

    marker_center = (int(size * 0.18), int(size * 0.18))
    marker_radius = max(2, size // 12)
    marker = (y - marker_center[0]) ** 2 + (x - marker_center[1]) ** 2 <= marker_radius**2
    image[marker] = np.array([0.98, 0.88, 0.12], dtype=np.float32)

    rect_top = int(local.integers(size * 0.58, size * 0.76))
    rect_left = int(local.integers(size * 0.08, size * 0.22))
    rect = (y >= rect_top) & (y < rect_top + max(2, size // 8)) & (x >= rect_left) & (x < rect_left + max(3, size // 5))
    image[rect] = 0.5 * image[rect] + 0.5 * local.uniform(0.0, 1.0, size=3)

    return np.clip(image, 0.0, 1.0).astype(np.float32)


def make_image_dataset(count: int = 96, size: int = 32, seed: int = 7) -> np.ndarray:
    return np.stack([make_demo_image(i, size=size, seed=seed) for i in range(count)], axis=0)


def resize_nearest(image: np.ndarray, size: int = 32) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.float32 and arr.dtype != np.float64:
        arr = arr.astype(np.float32) / 255.0
    arr = np.clip(arr.astype(np.float32), 0.0, 1.0)
    h, w = arr.shape[:2]
    y_idx = np.linspace(0, h - 1, size).astype(int)
    x_idx = np.linspace(0, w - 1, size).astype(int)
    return arr[y_idx][:, x_idx]


def to_display_image(image: np.ndarray, scale: int = 6) -> np.ndarray:
    clipped = np.clip(image, 0.0, 1.0)
    if scale > 1:
        clipped = np.repeat(np.repeat(clipped, scale, axis=0), scale, axis=1)
    return (clipped * 255).round().astype(np.uint8)


def make_rotation_dataset(base_count: int = 96, size: int = 32, seed: int = 11) -> tuple[np.ndarray, np.ndarray]:
    base_images = make_image_dataset(base_count, size=size, seed=seed)
    images: list[np.ndarray] = []
    labels: list[int] = []
    for image in base_images:
        for label in range(4):
            images.append(np.rot90(image, label, axes=(0, 1)).copy())
            labels.append(label)

    rng = _rng(seed + 1234)
    order = rng.permutation(len(images))
    return np.stack(images, axis=0)[order], np.asarray(labels, dtype=np.int64)[order]


def _flatten_images(images: np.ndarray) -> np.ndarray:
    return images.reshape(images.shape[0], -1).astype(np.float32) - 0.5


def predict_rotation_probs(model: RotationModel, images: np.ndarray) -> np.ndarray:
    if images.ndim == 3:
        images = images[None, ...]
    x = _flatten_images(images)
    return _softmax(x @ model.weights + model.bias)


def train_rotation_classifier(
    base_count: int = 96,
    image_size: int = 32,
    epochs: int = 18,
    lr: float = 0.85,
    seed: int = 11,
) -> dict[str, object]:
    images, labels = make_rotation_dataset(base_count, size=image_size, seed=seed)
    x = _flatten_images(images)
    y = labels
    y_one_hot = _one_hot(y, 4)

    split = int(len(x) * 0.8)
    x_train, y_train, yh_train = x[:split], y[:split], y_one_hot[:split]
    x_val, y_val = x[split:], y[split:]

    rng = _rng(seed + 202)
    weights = rng.normal(0.0, 0.015, size=(x.shape[1], 4)).astype(np.float32)
    bias = np.zeros(4, dtype=np.float32)
    initial_model = RotationModel(weights.copy(), bias.copy(), image_size)
    model = RotationModel(weights, bias, image_size)

    history: list[dict[str, float]] = []
    for epoch in range(1, int(epochs) + 1):
        probs = _softmax(x_train @ model.weights + model.bias)
        loss = -np.sum(yh_train * np.log(probs + 1e-8)) / x_train.shape[0]
        grad_logits = (probs - yh_train) / x_train.shape[0]
        grad_w = x_train.T @ grad_logits
        grad_b = grad_logits.sum(axis=0)

        model.weights -= lr * grad_w.astype(np.float32)
        model.bias -= lr * grad_b.astype(np.float32)

        train_loss, train_acc = _classification_metrics(images[:split], y_train, model)
        val_loss, val_acc = _classification_metrics(images[split:], y_val, model)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "batch_loss": float(loss),
            }
        )

    sample_base = make_demo_image(999, size=image_size, seed=seed)
    sample_images = np.stack([np.rot90(sample_base, k, axes=(0, 1)).copy() for k in range(4)], axis=0)
    sample_labels = np.arange(4, dtype=np.int64)
    initial_probs = predict_rotation_probs(initial_model, sample_images)
    final_probs = predict_rotation_probs(model, sample_images)

    return {
        "model": model,
        "history": history,
        "sample_images": sample_images,
        "sample_labels": sample_labels,
        "initial_probs": initial_probs,
        "final_probs": final_probs,
    }


def mask_images(
    images: np.ndarray,
    mask_ratio: float = 0.5,
    patch_size: int = 4,
    seed: int | np.random.Generator = 0,
    mask_value: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    if images.ndim == 3:
        images = images[None, ...]
    rng = seed if isinstance(seed, np.random.Generator) else _rng(int(seed))
    masked = images.copy()
    mask = np.zeros_like(masked, dtype=bool)
    batch, height, width, _ = images.shape
    patches_y = height // patch_size
    patches_x = width // patch_size
    patch_count = patches_y * patches_x
    choose_count = int(np.clip(round(patch_count * mask_ratio), 1, patch_count))

    for i in range(batch):
        chosen = rng.choice(patch_count, size=choose_count, replace=False)
        for patch_id in chosen:
            py = (patch_id // patches_x) * patch_size
            px = (patch_id % patches_x) * patch_size
            masked[i, py : py + patch_size, px : px + patch_size, :] = mask_value
            mask[i, py : py + patch_size, px : px + patch_size, :] = True

    return masked.astype(np.float32), mask


def _ae_forward(model: AutoencoderModel, x_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hidden = np.tanh(x_flat @ model.w1 + model.b1)
    out = hidden @ model.w2 + model.b2
    return hidden, out


def reconstruct_images(model: AutoencoderModel, masked_images: np.ndarray) -> np.ndarray:
    if masked_images.ndim == 3:
        masked_images = masked_images[None, ...]
    x_flat = masked_images.reshape(masked_images.shape[0], -1).astype(np.float32)
    _, out = _ae_forward(model, x_flat)
    recon = out.reshape(masked_images.shape)
    return np.clip(recon, 0.0, 1.0).astype(np.float32)


def _adam_update(
    params: list[np.ndarray],
    grads: list[np.ndarray],
    state: dict[str, list[np.ndarray] | int],
    lr: float,
) -> None:
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    state["t"] = int(state["t"]) + 1
    t = int(state["t"])
    m_list = state["m"]  # type: ignore[assignment]
    v_list = state["v"]  # type: ignore[assignment]

    for param, grad, m, v in zip(params, grads, m_list, v_list):
        m *= beta1
        m += (1.0 - beta1) * grad
        v *= beta2
        v += (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1**t)
        v_hat = v / (1.0 - beta2**t)
        param -= lr * m_hat / (np.sqrt(v_hat) + eps)


def _masked_mse(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return float(np.mean((pred - target) ** 2))
    return float(np.mean((pred[mask] - target[mask]) ** 2))


def train_masked_autoencoder(
    image_count: int = 96,
    image_size: int = 32,
    mask_ratio: float = 0.5,
    patch_size: int = 4,
    hidden_dim: int = 64,
    epochs: int = 24,
    lr: float = 0.012,
    batch_size: int = 32,
    seed: int = 23,
) -> dict[str, object]:
    images = make_image_dataset(image_count, size=image_size, seed=seed)
    rng = _rng(seed + int(mask_ratio * 1000) + 919)
    feature_dim = image_size * image_size * 3

    model = AutoencoderModel(
        w1=rng.normal(0.0, 1.0 / np.sqrt(feature_dim), size=(feature_dim, hidden_dim)).astype(np.float32),
        b1=np.zeros(hidden_dim, dtype=np.float32),
        w2=rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim, feature_dim)).astype(np.float32),
        b2=np.zeros(feature_dim, dtype=np.float32),
        image_size=image_size,
        hidden_dim=hidden_dim,
    )
    params = [model.w1, model.b1, model.w2, model.b2]
    state: dict[str, list[np.ndarray] | int] = {
        "t": 0,
        "m": [np.zeros_like(p) for p in params],
        "v": [np.zeros_like(p) for p in params],
    }

    fixed_original = make_demo_image(800, size=image_size, seed=seed)
    fixed_masked, fixed_mask = mask_images(
        fixed_original, mask_ratio=mask_ratio, patch_size=patch_size, seed=seed + 5000
    )
    initial_recon = reconstruct_images(model, fixed_masked)[0]

    history: list[dict[str, float]] = []
    for epoch in range(1, int(epochs) + 1):
        order = rng.permutation(len(images))
        epoch_losses: list[float] = []
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            batch = images[idx]
            masked, mask = mask_images(batch, mask_ratio=mask_ratio, patch_size=patch_size, seed=rng)
            x_flat = masked.reshape(masked.shape[0], -1)
            y_flat = batch.reshape(batch.shape[0], -1)
            mask_flat = mask.reshape(mask.shape[0], -1).astype(np.float32)

            hidden, out = _ae_forward(model, x_flat)
            err = (out - y_flat) * mask_flat
            denom = max(float(mask_flat.sum()), 1.0)
            loss = float(np.sum(err * err) / denom)
            epoch_losses.append(loss)

            grad_out = (2.0 / denom) * err
            grad_w2 = hidden.T @ grad_out
            grad_b2 = grad_out.sum(axis=0)
            grad_hidden = grad_out @ model.w2.T
            grad_z1 = grad_hidden * (1.0 - hidden * hidden)
            grad_w1 = x_flat.T @ grad_z1
            grad_b1 = grad_z1.sum(axis=0)
            _adam_update(
                params,
                [
                    grad_w1.astype(np.float32),
                    grad_b1.astype(np.float32),
                    grad_w2.astype(np.float32),
                    grad_b2.astype(np.float32),
                ],
                state,
                lr=lr,
            )

        recon = reconstruct_images(model, fixed_masked)[0]
        fixed_mask_bool = fixed_mask[0]
        history.append(
            {
                "epoch": float(epoch),
                "train_masked_mse": float(np.mean(epoch_losses)),
                "sample_masked_mse": _masked_mse(recon, fixed_original, fixed_mask_bool),
                "sample_full_mse": float(np.mean((recon - fixed_original) ** 2)),
            }
        )

    final_recon = reconstruct_images(model, fixed_masked)[0]
    return {
        "model": model,
        "history": history,
        "sample_original": fixed_original,
        "sample_masked": fixed_masked[0],
        "sample_mask": fixed_mask[0],
        "initial_recon": initial_recon,
        "final_recon": final_recon,
        "mask_ratio": float(mask_ratio),
    }


def summarize_mask_results(results: Iterable[dict[str, object]]) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for result in results:
        history = result["history"]  # type: ignore[index]
        last = history[-1]  # type: ignore[index]
        rows.append(
            {
                "mask_ratio": f"{float(result['mask_ratio']) * 100:.0f}%",
                "final_masked_mse": float(last["sample_masked_mse"]),
                "final_full_mse": float(last["sample_full_mse"]),
            }
        )
    return rows
