#!/usr/bin/env python3
"""Step 2: tune the book detector on the crops made by crops.py.

    python3 training/train.py CROPS_DIR book_detector.onnx

Needs TensorFlow. It starts from the general YOLOX-s detector, which bookspotter
downloads, and takes about nine minutes on an M3 with 3000 crops.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

from network import Network, np, tf

START = Path.home() / ".cache" / "bookspotter" / "yolox_s.onnx"
SIZE, BATCH, BOOK = 448, 8, 73
RATE, PASSES = 1.5e-4, 2
FROZEN = 0.45  # share of the layers, from the first, left as they were


def anchors() -> tuple[tf.Tensor, tf.Tensor]:
    grid, stride = [], []
    for step in (8, 16, 32):
        ys, xs = np.mgrid[:SIZE // step, :SIZE // step]
        grid.append(np.stack([xs, ys], -1).reshape(-1, 2))
        stride.append(np.full((xs.size, 1), step))
    return tf.constant(np.concatenate(grid), tf.float32), tf.constant(np.concatenate(stride), tf.float32)


GRID, STRIDE = anchors()
CENTRE = (GRID + 0.5) * STRIDE


def area(box: tf.Tensor) -> tf.Tensor:
    return tf.reduce_prod(tf.maximum(box[..., 2:] - box[..., :2], 0.0), -1)


def shared(a: tf.Tensor, b: tf.Tensor) -> tf.Tensor:
    return tf.reduce_prod(tf.maximum(tf.minimum(a[..., 2:], b[..., 2:]) - tf.maximum(a[..., :2], b[..., :2]), 0.0), -1)


def assign(boxes: tf.Tensor, scores: tf.Tensor, books: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """Which anchors answer for a book, for which one, and how well they fit it now.
    Each book gets the few anchors that suit it best (YOLOX's SimOTA)."""
    book, at = books[:, :, None], CENTRE[None, None]
    inside = tf.reduce_all((at > book[..., :2]) & (at < book[..., 2:]), -1)
    near = tf.reduce_all(tf.abs(at - (book[..., :2] + book[..., 2:]) / 2) < 2.5 * STRIDE[None, None], -1)
    able = (inside | near) & (books[..., 2] > 0)[..., None]
    common = shared(book, boxes[:, None])
    fit = common / tf.maximum(area(book) + area(boxes[:, None]) - common, 1e-6) * tf.cast(able, tf.float32)
    cost = (-tf.math.log(tf.clip_by_value(scores[:, None], 1e-6, 1.0)) - 3 * tf.math.log(fit + 1e-8)
            + 1e5 * tf.cast(~(inside & near), tf.float32) + 1e9 * tf.cast(~able, tf.float32))
    count = tf.clip_by_value(tf.cast(tf.reduce_sum(tf.math.top_k(fit, 10)[0], -1), tf.int32), 1, 10)
    limit = tf.gather(-tf.math.top_k(-cost, 10)[0], count - 1, batch_dims=2)[..., None]
    chosen = (cost <= limit) & able & (cost < 1e8)
    best = tf.argmin(tf.where(chosen, cost, 1e12), 1, output_type=tf.int32)
    return tf.reduce_any(chosen, 1), best, tf.gather(tf.transpose(fit, [0, 2, 1]), best, batch_dims=2)


def loss(network: Network, images: tf.Tensor, books: tf.Tensor, ignore: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """The loss, and the mean overlap of the finds with their books."""
    out = network(tf.cast(images, tf.float32))
    centre, size = (out[..., :2] + GRID) * STRIDE, tf.exp(tf.minimum(out[..., 2:4], 6.0)) * STRIDE
    boxes = tf.concat([centre - size / 2, centre + size / 2], -1)
    object_, book = out[..., 4], out[..., 5 + BOOK]
    answers, which, fit = assign(tf.stop_gradient(boxes), tf.stop_gradient(tf.sigmoid(object_) * tf.sigmoid(book)), books)
    answers, fit = tf.cast(answers, tf.float32), tf.stop_gradient(fit)
    count = tf.maximum(tf.reduce_sum(answers), 1.0)
    target = tf.gather(books, which, batch_dims=1)
    common = shared(target, boxes)
    union = area(target) + area(boxes) - common
    around = tf.reduce_prod(tf.maximum(target[..., 2:], boxes[..., 2:]) - tf.minimum(target[..., :2], boxes[..., :2]), -1)
    overlap = common / tf.maximum(union, 1e-6)
    off = 1 - overlap + (around - union) / tf.maximum(around, 1e-6)
    # Cut-off and unclear books are neither right nor wrong.
    unclear = tf.reduce_any(tf.reduce_all((CENTRE[None, None] > ignore[:, :, None, :2])
                                          & (CENTRE[None, None] < ignore[:, :, None, 2:]), -1), 1)
    judged = tf.maximum(answers, tf.cast(~unclear, tf.float32))
    entropy = tf.nn.sigmoid_cross_entropy_with_logits
    total = (5 * tf.reduce_sum(off * answers) + tf.reduce_sum(entropy(answers, object_) * judged)
             + tf.reduce_sum(entropy(fit * answers, book) * answers))
    return total / count, tf.reduce_sum(overlap * answers) / count


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune the book detector on crops made by crops.py.")
    parser.add_argument("crops", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not START.exists():
        raise SystemExit(f"{START} is missing: delete book_detector.onnx and run bookspotter once to download it.")
    images, marks = np.load(args.crops / "images.npy", mmap_mode="r"), np.load(args.crops / "marks.npz")
    books, ignore = marks["books"], marks["ignore"]
    network = Network(str(START))
    tuned = [network.weights[n] for layer in network.layers[int(len(network.layers) * FROZEN):] for n in layer]
    smooth = [tf.Variable(v, trainable=False) for v in tuned]  # running average, steadier than the last step
    optimiser = tf.keras.optimizers.AdamW(RATE, weight_decay=1e-4, beta_2=0.99)
    optimiser.build(tuned)

    @tf.function(input_signature=[tf.TensorSpec((BATCH, SIZE, SIZE, 3), tf.uint8), tf.TensorSpec((BATCH, None, 4)),
                                  tf.TensorSpec((BATCH, None, 4)), tf.TensorSpec(()), tf.TensorSpec(())])
    def learn(x, y, skip, rate, keep):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(tuned)
            value, overlap = loss(network, x, y, skip)
        slopes, _ = tf.clip_by_global_norm(tape.gradient(value, tuned), 10.0)
        optimiser.learning_rate.assign(rate)
        optimiser.apply_gradients(zip(slopes, tuned))
        for average, weight in zip(smooth, tuned):
            average.assign(keep * average + (1 - keep) * weight)
        return value, overlap

    rng = np.random.default_rng(0)
    order = np.concatenate([rng.permutation(len(images)) for _ in range(PASSES)])
    steps, began, recent = len(order) // BATCH, time.time(), []
    for step in range(steps):
        pick = np.sort(order[step * BATCH:(step + 1) * BATCH])
        most = max(1, int((books[pick][..., 2] > 0).sum(1).max()))
        rate = RATE * min(1, (step + 1) / 60) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        recent.append([float(v) for v in learn(images[pick], books[pick][:, :(most + 31) // 32 * 32], ignore[pick],
                                               rate, min(0.995, (1 + step) / (10 + step)))])
        if (step + 1) % 50 == 0 or step + 1 == steps:
            print("step {}/{}  {:.0f}s  loss {:.2f}  overlap {:.2f}".format(
                step + 1, steps, time.time() - began, *np.mean(recent[-50:], 0)), flush=True)
    for average, weight in zip(smooth, tuned):
        weight.assign(average)
    network.save(str(args.output))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
