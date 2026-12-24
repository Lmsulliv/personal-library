"""The YOLOX book detector as a trainable TensorFlow network.

Reads the network from an ONNX file and writes tuned weights back into a copy of
it, so bookspotter runs the result exactly as it runs the original. Needs only
TensorFlow and numpy: the few parts of the ONNX format used are read here.
"""
from __future__ import annotations

import os
import struct

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf


def _varint(data: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        at += 1
        value |= (byte & 127) << shift
        shift += 7
        if byte < 128:
            return value, at


def _fields(data: bytes, at: int, end: int):
    """Protobuf fields as (number, kind, value); a value is a span if kind is 2."""
    while at < end:
        key, at = _varint(data, at)
        number, kind = key >> 3, key & 7
        if kind == 0:
            value, at = _varint(data, at)
        elif kind == 2:
            size, at = _varint(data, at)
            value, at = (at, at + size), at + size
        elif kind == 5:
            value, at = struct.unpack("<f", data[at:at + 4])[0], at + 4
        else:
            raise ValueError(f"unexpected field kind {kind} in the ONNX file")
        yield number, kind, value


def _integers(data: bytes, kind: int, value) -> list[int]:
    if kind == 0:
        return [value]
    found, (at, end) = [], value
    while at < end:
        number, at = _varint(data, at)
        found.append(number)
    return found


def _read(data: bytes) -> tuple[list[dict], dict[str, tuple[list[int], tuple[int, int]]]]:
    """The network's steps in order, and each weight's shape and place in the file."""
    text = lambda span: data[span[0]:span[1]].decode()
    graph = next(v for n, _, v in _fields(data, 0, len(data)) if n == 7)
    steps, weights = [], {}
    for number, _, span in _fields(data, *graph):
        if number == 1:
            step = {"in": [], "out": [], "op": "", "set": {}}
            for n, _, value in _fields(data, *span):
                if n == 1:
                    step["in"].append(text(value))
                elif n == 2:
                    step["out"].append(text(value))
                elif n == 4:
                    step["op"] = text(value)
                elif n == 5:
                    name, one, several = "", None, []
                    for m, kind, v in _fields(data, *value):
                        if m == 1:
                            name = text(v)
                        elif m == 3:
                            one = v
                        elif m == 8:
                            several += _integers(data, kind, v)
                    step["set"][name] = several or one
            steps.append(step)
        elif number == 5:
            shape, name, place = [], "", None
            for n, kind, value in _fields(data, *span):
                if n == 1:
                    shape += _integers(data, kind, value)
                elif n == 8:
                    name = text(value)
                elif n == 9:
                    place = value
            weights[name] = (shape, place)
    return steps, weights


class Network:
    def __init__(self, path: str):
        with open(path, "rb") as file:
            self.data = file.read()
        self.steps, self.places = _read(self.data)
        self.layers = [step["in"][1:3] for step in self.steps if step["op"] == "Conv"]  # (weights, bias)
        self.weights = {}
        for name in (n for layer in self.layers for n in layer):
            shape, (a, b) = self.places[name]
            value = np.frombuffer(self.data[a:b], "<f4").reshape(shape)
            self.weights[name] = tf.Variable(value.transpose(2, 3, 1, 0) if value.ndim == 4 else value)

    def __call__(self, images: tf.Tensor) -> tf.Tensor:
        """BGR images (0-255) -> one row per anchor: box, then unsquashed scores."""
        made = {}
        unsquashed = {}
        outputs = []
        corners = [images[:, y::2, x::2] for x in (0, 1) for y in (0, 1)]
        for step in self.steps:
            op, take, name = step["op"], step["in"], step["out"][0]
            if op == "Slice":  # only the first step, done in one go above
                continue
            if op == "Concat":
                if step["set"]["axis"] == 2:
                    break
                made[name] = tf.concat([unsquashed.get(t, made[t]) for t in take] if made else corners, -1)
            elif op == "Conv":
                pad = step["set"]["pads"][0]
                padded = tf.pad(made[take[0]], [[0, 0], [pad, pad], [pad, pad], [0, 0]])
                made[name] = tf.nn.bias_add(tf.nn.conv2d(padded, self.weights[take[1]], step["set"]["strides"],
                                                         "VALID"), self.weights[take[2]])
            elif op == "Sigmoid":
                made[name], unsquashed[name] = tf.sigmoid(made[take[0]]), made[take[0]]
            elif op == "Mul":
                made[name] = tf.nn.silu(made[take[0]])
            elif op == "Add":
                made[name] = made[take[0]] + made[take[1]]
            elif op == "MaxPool":
                made[name] = tf.nn.max_pool2d(made[take[0]], step["set"]["kernel_shape"], 1, "SAME")
            elif op == "Resize":
                made[name] = tf.repeat(tf.repeat(made[take[0]], 2, 1), 2, 2)
            elif op == "Reshape":
                value = made[take[0]]
                outputs.append(tf.reshape(value, [tf.shape(value)[0], -1, 85]))
        return tf.concat(outputs, 1)

    def save(self, path: str) -> None:
        data = bytearray(self.data)
        for name, weight in self.weights.items():
            value = weight.numpy()
            a, b = self.places[name][1]
            data[a:b] = (value.transpose(3, 2, 0, 1) if value.ndim == 4 else value).astype("<f4").tobytes()
        with open(path, "wb") as file:
            file.write(data)
