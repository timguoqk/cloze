import argparse
import os
import time
import tensorflow as tf
from tensorboard.plugins import projector
from util import softmax, orthogonal_initializer, gru_bias_initializer

parser = argparse.ArgumentParser(
    description='Attention-over-Attention reader for cloze style tasks.')
parser.add_argument('--vocab_size', type=int, default=14061,
                    help='Vocabulary size')
parser.add_argument('--embedding_size', type=int, default=384,
                    help='Embedding dimension')
parser.add_argument('--hidden_size', type=int, default=256,
                    help='Hidden units')
parser.add_argument('--batch_size', type=int, default=20, help='Batch size')
parser.add_argument('--epochs', type=int, default=4,
                    help='Number of epochs to train/test')
parser.add_argument('--training', type=lambda s: s.lower() == 'true',
                    default=True, help='Training or testing a model')
parser.add_argument('--name', default='aoa',
                    help='Model name (used for statistics and model path')
parser.add_argument('--dropout_keep_prob', type=float, default=0.7,
                    help='Keep prob for embedding dropout')
parser.add_argument('--l2_reg', type=float, default=0.0001,
                    help='l2 regularization for embeddings')

FLAGS, _ = parser.parse_known_args()

model_path = 'models/' + FLAGS.name

if not os.path.exists(model_path):
    os.makedirs(model_path)

RECORDS = ['clozes.tfrecords', 'validation.tfrecords', 'test.tfrecords']


def dense_and_mask(sparse):
    """
    Densify one batched VarLenFeature, alongside the 0/1 mask marking which
    entries of the padded result were really in the record. Replaces the old
    serialize_sparse/deserialize_many_sparse round trip through the batching
    queue, which tf.data does not need.
    """
    dense = tf.sparse.to_dense(sparse)
    weights = tf.sparse.to_dense(tf.SparseTensor(
        sparse.indices, tf.ones_like(sparse.values, dtype=tf.int32),
        sparse.dense_shape))
    return dense, weights


def parse_records(serialized):
    features = tf.io.parse_example(
        serialized,
        features={
            'document': tf.io.VarLenFeature(tf.int64),
            'query': tf.io.VarLenFeature(tf.int64),
            'answer': tf.io.FixedLenFeature([], tf.int64),
            'choices': tf.io.FixedLenFeature([4], tf.int64)
        })

    document_batch, document_weights = dense_and_mask(features['document'])
    query_batch, query_weights = dense_and_mask(features['query'])
    answer_batch = features['answer']
    choices_batch = features['choices']

    return document_batch, document_weights, query_batch, query_weights, answer_batch, choices_batch


def read_records(index=0):
    """
    Build the input pipeline for one of the three splits, indexed the way the
    old tf.QueueBase.from_list was: 0 train, 1 validation, 2 test.
    """
    dataset = tf.data.TFRecordDataset([RECORDS[index]])
    dataset = dataset.repeat(FLAGS.epochs)
    dataset = dataset.shuffle(2000)
    dataset = dataset.batch(FLAGS.batch_size, drop_remainder=True)
    dataset = dataset.map(parse_records)
    return dataset.prefetch(tf.data.AUTOTUNE)


def bidirectional_gru(name):
    """
    The document/query encoder. The orthogonal initializer used to come from
    the enclosing variable_scope; Keras wants it on the layer itself.
    """
    def gru(go_backwards=False):
        return tf.keras.layers.GRU(
            FLAGS.hidden_size,
            return_sequences=True,
            go_backwards=go_backwards,
            reset_after=False,
            zero_output_for_mask=True,
            kernel_initializer=orthogonal_initializer(),
            recurrent_initializer=orthogonal_initializer(),
            bias_initializer=gru_bias_initializer())
    return tf.keras.layers.Bidirectional(
        gru(), backward_layer=gru(go_backwards=True), merge_mode=None,
        name=name)


class AoAReader(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.embedding = self.add_weight(
            name='embedding',
            shape=[FLAGS.vocab_size, FLAGS.embedding_size],
            initializer=tf.random_uniform_initializer(minval=-0.05,
                                                      maxval=0.05))
        self.document_rnn = bidirectional_gru('document')
        self.query_rnn = bidirectional_gru('query')

    def call(self, documents, doc_mask, query, query_mask):
        regularizer = tf.nn.l2_loss(self.embedding)

        doc_emb = tf.nn.dropout(tf.nn.embedding_lookup(
            self.embedding, documents), rate=1 - FLAGS.dropout_keep_prob)

        query_emb = tf.nn.dropout(tf.nn.embedding_lookup(
            self.embedding, query), rate=1 - FLAGS.dropout_keep_prob)

        doc_len = tf.reduce_sum(doc_mask, axis=1)
        h_doc = tf.concat(self.document_rnn(
            doc_emb, mask=tf.cast(doc_mask, tf.bool)), axis=2)

        h_query = tf.concat(self.query_rnn(
            query_emb, mask=tf.cast(query_mask, tf.bool)), axis=2)

        M = tf.matmul(h_doc, h_query, transpose_b=True)
        M_mask = tf.matmul(tf.cast(tf.expand_dims(doc_mask, -1), tf.float32),
                           tf.cast(tf.expand_dims(query_mask, 1), tf.float32))

        alpha = softmax(M, 1, M_mask)
        beta = softmax(M, 2, M_mask)

        query_importance = tf.expand_dims(tf.reduce_sum(
            beta, 1) / tf.cast(tf.expand_dims(doc_len, -1), tf.float32), -1)

        s = tf.squeeze(tf.matmul(alpha, query_importance), [2])

        unpacked_s = zip(tf.unstack(s, FLAGS.batch_size),
                         tf.unstack(documents, FLAGS.batch_size))
        y_hat = tf.stack([
            tf.math.unsorted_segment_sum(attentions, sentence_ids,
                                         FLAGS.vocab_size)
            for (attentions, sentence_ids) in unpacked_s
        ])

        return y_hat, regularizer


def evaluate(y_hat, regularizer, answer, choices):
    """
    Compute the loss and the multiple choice accuracy for one batch.
    """
    # Equivalent to: relevant = tf.gather_nd(y_hat, index)
    index_base = tf.range(0, FLAGS.batch_size) * FLAGS.vocab_size
    index = index_base + tf.cast(answer, tf.int32)
    flat = tf.reshape(y_hat, [-1])
    relevant = tf.gather(flat, index)

    flat_choices = tf.reshape(choices, [-1])
    choices_index = tf.reshape(tf.tile(tf.reshape(index_base, [-1, 1]), [1, 4]), [-1]) + tf.cast(flat_choices, tf.int32)
    relevant_c = tf.gather(flat, choices_index)
    relevant_c_reshaped = tf.reshape(relevant_c, [FLAGS.batch_size, 4])
    num_arg_max = tf.argmax(relevant_c_reshaped, 1)
    index_nam = tf.range(0, FLAGS.batch_size) * 4 + tf.cast(num_arg_max,
                                                            tf.int32)
    indices = tf.gather(flat_choices, index_nam)

    # mean cause reg is independent of batch size
    loss = -tf.reduce_mean(tf.math.log(relevant + 1e-10)) + FLAGS.l2_reg * regularizer
    # loss = -tf.reduce_mean(tf.math.log(relevant + 1e-16)) + tf.reduce_mean(tf.math.log(relevant_c + 1e-16)) / 4 + FLAGS.l2_reg * regularizer

    accuracy = tf.reduce_mean(tf.cast(
        tf.equal(indices, answer), tf.float32))

    return loss, accuracy


@tf.function(reduce_retracing=True)
def train_step(model, optimizer, global_step, batch):
    document, doc_weight, query, query_weight, answer, choices = batch
    with tf.GradientTape() as tape:
        y_hat, regularizer = model(document, doc_weight, query, query_weight)
        loss, accuracy = evaluate(y_hat, regularizer, answer, choices)
    grads = tape.gradient(loss, model.trainable_variables)
    capped_grads = [tf.clip_by_value(grad, -5, 5) for grad in grads]
    optimizer.apply_gradients(zip(capped_grads, model.trainable_variables))
    global_step.assign_add(1)
    return loss, accuracy


@tf.function(reduce_retracing=True)
def test_step(model, batch):
    document, doc_weight, query, query_weight, answer, choices = batch
    y_hat, regularizer = model(document, doc_weight, query, query_weight)
    _, accuracy = evaluate(y_hat, regularizer, answer, choices)
    return accuracy


def main():
    dataset = read_records(0 if FLAGS.training else 2)

    model = AoAReader()
    optimizer = tf.keras.optimizers.Adam()
    global_step = tf.Variable(0, name="global_step", trainable=False,
                              dtype=tf.int64)

    summary_writer = tf.summary.create_file_writer(model_path)
    # Visualize embeddings
    config = projector.ProjectorConfig()
    # You can add multiple embeddings. Here we add only one.
    embedding = config.embeddings.add()
    embedding.tensor_name = 'embedding'
    embedding.metadata_path = './vocab.csv'

    # Saves a configuration file that TensorBoard will read during startup.
    projector.visualize_embeddings(model_path, config)

    saver = tf.train.Checkpoint(model=model, optimizer=optimizer,
                                global_step=global_step)
    manager = tf.train.CheckpointManager(saver, model_path, max_to_keep=5)
    if manager.latest_checkpoint:
        print('Restoring ' + manager.latest_checkpoint)
        # Partial: the RNN weights only exist once the layers have been built,
        # so they are restored lazily on the first batch. This stands in for
        # the old not_included list of queue-runner bookkeeping variables.
        saver.restore(manager.latest_checkpoint).expect_partial()

    start_time = time.time()
    accumulated_accuracy = 0
    step = 0
    if FLAGS.training:
        for batch in dataset:
            loss_t, acc = train_step(model, optimizer, global_step, batch)
            step = int(global_step)
            elapsed_time, start_time = time.time() - start_time, time.time()
            print(step, float(loss_t), float(acc), elapsed_time)
            if step % 3 == 0:
                with summary_writer.as_default():
                    tf.summary.scalar('loss', loss_t, step=step)
                    tf.summary.scalar('accuracy', acc, step=step)
            if step % 50 == 1:
                manager.save(checkpoint_number=step)
    else:
        for batch in dataset:
            acc = test_step(model, batch)
            step += 1
            accumulated_accuracy += (float(acc) - accumulated_accuracy) / step
            elapsed_time, start_time = time.time() - start_time, time.time()
            print(accumulated_accuracy, float(acc), elapsed_time)
    print('Done!')
    manager.save(checkpoint_number=step)
    summary_writer.close()


if __name__ == "__main__":
    main()
