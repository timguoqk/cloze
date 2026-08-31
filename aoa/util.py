import numpy as np
import tensorflow as tf

# Softmax over axis


def softmax(target, axis, mask, epsilon=1e-12, name=None):
    with tf.name_scope(name or 'softmax'):
        max_axis = tf.reduce_max(target, axis, keepdims=True)
        target_exp = tf.exp(target - max_axis) * mask
        normalize = tf.reduce_sum(target_exp, axis, keepdims=True)
        softmax = target_exp / (normalize + epsilon)
        return softmax


# Keras clones a Bidirectional layer's cell through get_config/from_config, so
# the initializers below have to be registered, serializable objects rather
# than the plain closures TF 0.12 was happy with.


@tf.keras.utils.register_keras_serializable(package='cloze')
class Orthogonal(tf.keras.initializers.Initializer):
    '''
    From Lasagne and Keras. Reference: Saxe et al.,
    http://arxiv.org/abs/1312.6120
    '''

    def __init__(self, scale=1.1):
        self.scale = scale

    def __call__(self, shape, dtype=None):
        shape = tuple(shape)
        flat_shape = (shape[0], int(np.prod(shape[1:])))
        a = np.random.normal(0.0, 1.0, flat_shape)
        u, _, v = np.linalg.svd(a, full_matrices=False)
        # pick the one with the correct shape
        q = u if u.shape == flat_shape else v
        q = q.reshape(shape)  # this needs to be corrected to float32
        return tf.constant(self.scale * q[:shape[0], :shape[1]],
                           dtype=tf.float32)

    def get_config(self):
        return {'scale': self.scale}


@tf.keras.utils.register_keras_serializable(package='cloze')
class GRUBias(tf.keras.initializers.Initializer):
    '''
    The old tf.nn.rnn_cell.GRUCell started the update and reset gate biases at
    1.0 and the candidate bias at 0.0. Keras keeps all three in a single
    [3 * units] vector, ordered z, r, h.
    '''

    def __call__(self, shape, dtype=None):
        units = shape[0] // 3
        return tf.concat([tf.ones([2 * units], dtype=dtype),
                          tf.zeros([units], dtype=dtype)], axis=0)

    def get_config(self):
        return {}


def orthogonal_initializer(scale=1.1):
    return Orthogonal(scale)


def gru_bias_initializer():
    return GRUBias()
