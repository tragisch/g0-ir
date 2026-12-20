"""A deterministic Keras model for G0-IR import and round-trip execution."""

import tensorflow as tf

model = tf.keras.Sequential([
    tf.keras.layers.Dense(8, activation="relu",
                          kernel_initializer=tf.keras.initializers.GlorotUniform(seed=42)),
    tf.keras.layers.Dense(2, activation="softmax",
                          kernel_initializer=tf.keras.initializers.GlorotUniform(seed=43)),
])
example_inputs = (tf.constant([[1.0, -2.0, 3.0, -4.0]], dtype=tf.float32),)
