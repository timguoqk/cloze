import argparse
import numpy as np
import tensorflow as tf
import time
import pickle

NUM_CLOZES = 14
NUM_TRAINING_CLOZES = 127 - 14 + 15

PARSER = argparse.ArgumentParser(
    description='Bidirectional LSTM n-gram model for cloze completion.')

# Model Parameters
PARSER.add_argument('--num_steps', type=int, default=1,
                    help='Number of unrolled steps before backprop.')
PARSER.add_argument('--embedding_size', type=int, default=50,
                    help='Size of the Embeddings.')
PARSER.add_argument('--hidden_size', type=int, default=256,
                    help='Size of the LSTM Layer.')

# Training Parameters
PARSER.add_argument('--num_epochs', type=int, default=2,
                    help='Number of Training Epochs.')
PARSER.add_argument('--batch_size', type=int, default=20,
                    help='Size of a batch (for training).')
PARSER.add_argument('--learning_rate', type=float, default=1e-4,
                    help='Learning rate for Adam Optimizer.')
PARSER.add_argument('--dropout_prob', type=float, default=0.7,
                    help='Keep probability, for dropout.')
PARSER.add_argument('--eval_every', type=int, default=20000,
                    help='Print statistics every eval_every words.')
PARSER.add_argument('--num_lstm', type=int, default=4,
                    help='Number of LSTM layers.')

FLAGS, _ = PARSER.parse_known_args()


def variable_summaries(var, name, step):
    """Attach a lot of summaries to a Tensor."""
    with tf.name_scope('summaries'):
        mean = tf.reduce_mean(var)
        tf.summary.scalar('mean/' + name, mean, step=step)
        with tf.name_scope('stddev'):
            stddev = tf.sqrt(tf.reduce_mean(tf.square(var - mean)))
        tf.summary.scalar('stddev/' + name, stddev, step=step)
        tf.summary.scalar('max/' + name, tf.reduce_max(var), step=step)
        tf.summary.scalar('min/' + name, tf.reduce_min(var), step=step)
        tf.summary.histogram(name, var, step=step)


class BiRNN(tf.keras.Model):
    def __init__(self, vocab_size, embedding_size, num_steps, hidden_size,
                 batch_size, learning_rate):
        """
        Instantiate an RNNLangmod Model, with the necessary hyperparameters.

        :param vocab_size: Size of the vocabulary.
        :param num_steps: Number of words to feed into LSTM before performing
        a gradient update.
        :param hidden_size: Size of the LSTM Layer.
        :param num_layers: Number of stacked LSTM Layers in the model.
        :param batch_size: Batch size (for training).
        :param learning_rate: Learning rate for Adam Optimizer
        """
        super().__init__()
        self.vocab_size, self.embedding_size = vocab_size, embedding_size
        self.hidden, self.num_steps = hidden_size, num_steps
        self.bsz, self.learning_rate = batch_size, learning_rate

        # (Variable, name) pairs, for the Tensorboard summaries. Stands in for
        # the graph collection that tf.merge_all_summaries() used to walk.
        self.summarized = []

        # Instantiate Network Weights
        self.instantiate_weights()

        # Build the Training Operation
        self.optimizer = tf.keras.optimizers.Adam(self.learning_rate)

    def instantiate_weights(self):
        # Embedding Matrix
        self.E = self.weight_variable(
            [self.vocab_size, self.embedding_size], 'Embedding')

        # LSTM Cells
        # self.fw_cell = tf.keras.layers.LSTMCell(self.hidden)
        # self.bw_cell = tf.keras.layers.LSTMCell(self.hidden)

        self.fw_cell = tf.keras.layers.StackedRNNCells(
            [tf.keras.layers.LSTMCell(self.hidden)
             for _ in range(FLAGS.num_lstm)])
        self.bw_cell = tf.keras.layers.StackedRNNCells(
            [tf.keras.layers.LSTMCell(self.hidden)
             for _ in range(FLAGS.num_lstm)])

        # zero_output_for_mask reproduces what dynamic_rnn did with a
        # sequence_length: zero the outputs past the length, but freeze
        # (rather than zero) the state.
        self.fw_rnn = tf.keras.layers.RNN(
            self.fw_cell, return_sequences=True, return_state=True,
            zero_output_for_mask=True)
        self.bw_rnn = tf.keras.layers.RNN(
            self.bw_cell, return_sequences=True, return_state=True,
            zero_output_for_mask=True, go_backwards=True)

        # A list of [c, h] pairs, one per stacked layer, as zero_state gave.
        self.initial_state_fw = list(self.fw_cell.get_initial_state(
            batch_size=self.bsz, dtype=tf.float32))
        self.initial_state_bw = list(self.bw_cell.get_initial_state(
            batch_size=self.bsz, dtype=tf.float32))

        # Softmax Output
        self.softmax_w = self.weight_variable(
            [self.hidden * 2, self.vocab_size], 'Softmax_Weight')
        self.softmax_b = self.weight_variable(
            [self.vocab_size], 'Softmax_Bias')

        # Black magic
        self.bm_w = self.weight_variable([self.bsz * 5, self.bsz], 'BM_Weight')
        self.bm_b = self.weight_variable([self.bsz], 'BM_Bias')

    def call(self, x, initial_state_fw, initial_state_bw, keep_prob):
        """
        Run the inference computation for the model, going from the input to
        the output logits (before final softmax activation).

        :return Tuple of 2D Logits Tensor [bsz * steps, vocab],
        and Final States (forward, backward)
        """
        # Feed input through the Embedding Layer, Dropout.
        # Shape [bsz, steps, hidden]
        emb = tf.nn.embedding_lookup(self.E, x)
        drop_emb = tf.nn.dropout(emb, rate=1 - keep_prob)

        # TODO: ask TA
        sequence_len = tf.ones([self.bsz], dtype=tf.int32)
        mask = tf.sequence_mask(sequence_len, 5 * self.num_steps)
        # Feed input through the two RNNs
        # Shape [bsz, steps, hidden]
        out_fw, *f_states_fw = self.fw_rnn(
            drop_emb, mask=mask, initial_state=initial_state_fw)
        out_bw, *f_states_bw = self.bw_rnn(
            drop_emb, mask=mask, initial_state=initial_state_bw)
        # go_backwards leaves the outputs in reverse time order; put them back
        # the way bidirectional_dynamic_rnn handed them over.
        out_bw = tf.reverse(out_bw, axis=[1])
        # Reshape the outputs into a single 2D Tensor
        # Shape [bsz * steps, 2 * hidden]
        outputs = tf.transpose(tf.reshape(
            tf.concat([out_fw, out_bw], axis=0), [-1, 2 * self.hidden]))

        corrected = tf.transpose(tf.matmul(outputs, self.bm_w) + self.bm_b)

        # Feed through final layer, compute logits
        logits = tf.matmul(corrected, self.softmax_w) + \
            self.softmax_b   # Shape [bsz * steps, vocab]
        return logits, (f_states_fw, f_states_bw)

    def loss(self, logits, y):
        """
        Masked sparse softmax cross entropy, standing in for the removed
        tf.nn.seq2seq.sequence_loss_by_example. That op summed the weighted
        per-word cross entropy and divided by the total weight; with a single
        timestep and unit weights the division is a no-op.
        """
        targets = tf.reshape(y, [-1])
        weights = tf.ones([self.bsz * self.num_steps])
        crossent = tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=targets, logits=logits)
        seq_loss = crossent * weights / (weights + 1e-12)
        loss = tf.reduce_sum(seq_loss) / self.bsz
        return loss

    @tf.function
    def train_step(self, x, y, initial_state_fw, initial_state_bw, keep_prob):
        """
        Run one gradient update. The loss is the one computed before the
        update, matching the old (loss_val, train_op) fetch pair.
        """
        with tf.GradientTape() as tape:
            logits, final_states = self(
                x, initial_state_fw, initial_state_bw, keep_prob)
            loss = self.loss(logits, y)
        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        return loss, final_states

    @tf.function
    def test_step(self, x, y, initial_state_fw, initial_state_bw, keep_prob):
        """Run the forward pass only, fetching the logits and the loss."""
        logits, final_states = self(
            x, initial_state_fw, initial_state_bw, keep_prob)
        return logits, self.loss(logits, y), final_states

    def write_summaries(self, loss, step):
        """Write everything tf.merge_all_summaries() used to collect."""
        for var, name in self.summarized:
            variable_summaries(var, name, step)
        tf.summary.scalar('loss', loss, step=step)

    def weight_variable(self, shape, name):
        initial = tf.random.truncated_normal(shape, stddev=0.1)
        var = tf.Variable(initial, name=name)
        self.summarized.append((var, name))
        return var

    def bias_variable(self, shape, name):
        initial = tf.constant(0.1, shape=shape)
        var = tf.Variable(initial, name=name)
        self.summarized.append((var, name))
        return var


def read_cloze(i):
    x = np.array(test_clozes_data[i]['text_v'][:-1], dtype=int)
    y = np.array(test_clozes_data[i]['text_v'][1:], dtype=int)
    choices = test_clozes_data[i]['choices_v']
    keys = test_clozes_data[i]['keys_v']
    return x, y, choices, keys

def read_127jian14_cloze(i):
    x = np.array(clozes_data[i]['text_v'][:-1], dtype=int)
    y = np.array(clozes_data[i]['text_v'][1:], dtype=int)
    choices = clozes_data[i]['choices_v']
    keys = clozes_data[i]['keys_v']
    return x, y, choices, keys


def read_training_cloze(i):
    if i < len(clozes_data):
        return read_127jian14_cloze(i)
    i -= len(clozes_data)
    x = np.array(training_clozes_data[i]['text_v'][:-1], dtype=int)
    y = np.array(training_clozes_data[i]['text_v'][1:], dtype=int)
    choices = training_clozes_data[i]['choices_v']
    keys = training_clozes_data[i]['keys_v']
    newRes = []
    blank_i = 0
    for i in y:
        if i == vocab['BLANK']:
            newRes.append(keys[blank_i])
            blank_i += 1
        else:
            newRes.append(i)
    newy = np.array(newRes, dtype=int)
    return x, newy, choices, keys


def read_training():
    # with open('books_training', 'rb') as f:
    with open('more_generated_clozes', 'rb') as f:
        books_training = pickle.load(f)
    x = np.array(books_training[:-1])
    y = np.array(books_training[1:])
    return x, y


test_step_counter = 0
train_step_counter = 0


def test(birnn, saved_trace=False):
    global test_step_counter
    # Evaluate Test Perplexity
    test_loss, test_iters, total_correct, total_blanks = 0., 0, 0., 0
    d = {}  # error test
    for i in range(NUM_CLOZES):
        x, y, choices, keys = read_cloze(i)
        state_fw, state_bw = birnn.initial_state_fw, birnn.initial_state_bw
        blank_i = 0
        count_i = 0
        for s, e in zip(range(0, len(x - ex_bsz), ex_bsz),
                        range(ex_bsz, len(x), ex_bsz)):
            # Build the inputs and outputs for this window, and carry the
            # states over from the previous one.
            newx = x[s:e]
            #print (np.shape(newx))
            #print (newx)
            for batch in range(bsz):
                if x[s:e][batch] == vocab['BLANK']:
                    newx = np.append(newx, choices[count_i])
                    count_i += 1
                else:
                    newx = np.append(newx, x[s:e][batch])
                    newx = np.append(newx, x[s:e][batch])
                    newx = np.append(newx, x[s:e][batch])
                    newx = np.append(newx, x[s:e][batch])
            #print (newx)
            #print ("gets here")
            # Fetch the logits, loss, and final state
            logits, curr_loss, (state_fw, state_bw) = birnn.test_step(
                tf.constant(newx.reshape(bsz, 5 * steps), dtype=tf.int32),
                tf.constant(y[s:e].reshape(bsz, steps), dtype=tf.int32),
                state_fw, state_bw, FLAGS.dropout_prob)
            logits, curr_loss = logits.numpy(), float(curr_loss)
            if s % 200 == 0:
                with test_writer.as_default():
                    birnn.write_summaries(curr_loss, test_step_counter)
                test_step_counter += 1
            for batch in range(bsz):
                if y[s:e][batch] == vocab['BLANK']:
                    choices_d = {j: logits[batch][j]
                                 for j in range(len(logits[batch]))
                                 if j in choices[blank_i]}
                    if saved_trace:
                        d[(i, blank_i)] = {"logits": logits[batch],
                                           "choices": choices_d,
                                           "key": keys[blank_i],
                                           "correct": False}

                    choices_d_c = {j: choices_d[j]
                                   for j in choices_d
                                   if j != 14060}
                    if choices_d_c == {}:
                        choices_d_c = choices_d
                    if choices_d[keys[blank_i]] == max(choices_d_c.values()):
                        total_correct += 1
                        if saved_trace:
                            d[(i, blank_i)]["correct"] = True
                    total_blanks += 1
                    blank_i += 1

            # Update counters
            test_iters += steps
            test_loss += curr_loss

    if saved_trace:
        with open('error_analysis', 'wb') as f:
            pickle.dump(d, f)
    # Print Final Output
    print('Test Perplexity: {}'.format(np.exp(test_loss / test_iters)))
    print('Blank Accuracy: {}'.format(total_correct / total_blanks))


# Global variables
ex_bsz, bsz, steps = FLAGS.batch_size * \
    FLAGS.num_steps, FLAGS.batch_size, FLAGS.num_steps
with open('test_clozes', 'rb') as f:
    test_clozes_data = pickle.load(f)
with open('clozes', 'rb') as f:
    clozes_data = pickle.load(f)
with open('vocab', 'rb') as f:
    vocab = pickle.load(f)
with open('more_generated_clozes', 'rb') as f:
    training_clozes_data = pickle.load(f)


# Main Training Block
if __name__ == "__main__":
    print('Building the model')
    # Instantiate Model
    birnn = BiRNN(len(vocab), FLAGS.embedding_size, FLAGS.num_steps,
                  FLAGS.hidden_size, FLAGS.batch_size,
                  FLAGS.learning_rate)

    # Tensorboard writers
    train_writer = tf.summary.create_file_writer('./tensorboard/train')
    test_writer = tf.summary.create_file_writer('./tensorboard/test')

    # Checkpointing
    saver = tf.train.Checkpoint(model=birnn, optimizer=birnn.optimizer)

    # Start Training
    x, y = read_training()
    for epoch in range(FLAGS.num_epochs):
        for i in range(NUM_TRAINING_CLOZES):
            x, y, choices, keys = read_training_cloze(i)
            loss, iters, start_time = 0., 0, time.time()
            state_fw, state_bw = birnn.initial_state_fw, birnn.initial_state_bw
            blank_i = 0
            count_i = 0
            for start, end in zip(range(0, len(x) - ex_bsz, ex_bsz),
                                  range(ex_bsz, len(x), ex_bsz)):

                # Build the inputs and outputs for this window, and carry the
                # states over from the previous one.

                newx = x[start:end]
                for batch in range(bsz):
                    if x[start:end][batch] == vocab['BLANK']:
                        newx = np.append(newx, choices[count_i])
                        count_i += 1
                    else:
                        newx = np.append(newx, x[start:end][batch])
                        newx = np.append(newx, x[start:end][batch])
                        newx = np.append(newx, x[start:end][batch])
                        newx = np.append(newx, x[start:end][batch])

                # Run the training operation, fetch loss and update state.
                curr_loss, (state_fw, state_bw) = birnn.train_step(
                    tf.constant(newx.reshape(bsz, 5 * steps), dtype=tf.int32),
                    tf.constant(y[start:end].reshape(bsz, steps),
                                dtype=tf.int32),
                    state_fw, state_bw, FLAGS.dropout_prob)
                curr_loss = float(curr_loss)
                if start % 200 == 0:
                    with train_writer.as_default():
                        birnn.write_summaries(curr_loss, train_step_counter)
                train_step_counter += 1
                # Update counters
                loss, iters = loss + curr_loss, iters + steps

                # Print Evaluation Statistics
                if start % FLAGS.eval_every == 0:
                    print('Epoch {} Words {}>{} Perplexity: {}. {} seconds'
                          .format(epoch, start, end, np.exp(loss / iters),
                                  time.time() - start_time))
                    loss, iters = 0.0, 0
                    test(birnn)
                    saver.write('./model.ckpt')
    saver.write('./model.ckpt')
    test(birnn, saved_trace=True)

    train_writer.close()
    test_writer.close()
