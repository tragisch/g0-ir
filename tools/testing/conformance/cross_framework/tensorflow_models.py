"""TensorFlow sources with NCHW public inputs and native NHWC convolutions."""

import tensorflow as tf


class Network(tf.Module):
    def __init__(self, case, weights):
        super().__init__()
        self.case = case
        for name, value in weights.items():
            setattr(self, name, tf.Variable(value, trainable=False))

    @tf.function(autograph=False)
    def run(self, x, y=None, z=None):
        if self.case == "integer":
            return {"output_0": x}
        if self.case == "embedding":
            tokens = tf.gather(self.w1, x)
            return {"output_0": tf.reduce_mean(tokens, 1),
                    "output_1": tf.reduce_sum(tokens, 1, keepdims=True)}
        if self.case == "dense":
            hidden = tf.nn.relu(tf.matmul(x, self.w1, transpose_b=True) + self.b1)
            logits = tf.matmul(hidden, self.w2, transpose_b=True) + self.b2
            return {"output_0": logits, "output_1": tf.nn.softmax(logits)}
        if self.case == "cnn":
            conv = tf.nn.conv2d(tf.transpose(x, [0, 2, 3, 1]),
                                tf.transpose(self.kernel, [2, 3, 1, 0]), 1, "SAME")
            norm = tf.nn.batch_normalization(conv, self.mean, self.variance + 1,
                                             self.bias, self.scale + 1, 1e-5)
            pooled = tf.nn.max_pool2d(tf.nn.relu(norm), 2, 2, "VALID")
            return {"output_0": tf.transpose(pooled, [0, 3, 1, 2])}
        if self.case == "dilated":
            conv = tf.nn.conv2d(tf.transpose(x, [0, 2, 3, 1]),
                                tf.transpose(self.group_kernel, [2, 3, 1, 0]),
                                1, "VALID", dilations=2)
            pooled = tf.nn.avg_pool2d(conv, 2, 2, "VALID")
            return {"output_0": tf.transpose(pooled, [0, 3, 1, 2])}
        if self.case == "attention":
            probs = tf.nn.softmax(tf.matmul(x, y, transpose_b=True) * 0.5)
            return {"output_0": tf.matmul(probs, z), "output_1": probs}
        if self.case == "residual":
            centered = x - tf.reduce_mean(x, -1, keepdims=True)
            variance = tf.reduce_mean(tf.square(centered), -1, keepdims=True)
            norm = centered * tf.math.rsqrt(variance + 1e-5)
            gelu = tf.nn.gelu(norm * (self.gamma + 1) + self.beta, approximate=True)
            return {"output_0": x + gelu}
        if self.case == "broadcast":
            return {"output_0": tf.sin(x + y) * tf.sigmoid(x - y) / (1 + tf.abs(y)),
                    "output_1": tf.tanh(x * y)}
        raise ValueError(self.case)


def saved_model(case, weights, inputs, path):
    model = Network(case, weights)
    specs = [tf.TensorSpec(x.shape, x.dtype, name=f"input_{i}") for i, x in enumerate(inputs)]
    tf.saved_model.save(model, str(path), signatures=model.run.get_concrete_function(*specs))
    return tf.saved_model.load(str(path))
