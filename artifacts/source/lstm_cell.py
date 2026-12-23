
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers


@keras.utils.register_keras_serializable(
    package="Custom"
)
class LSTMCellScratch(layers.Layer):

    def __init__(self, units, **kwargs):

        super().__init__(**kwargs)

        self.units = int(units)

        self.state_size = [
            self.units,
            self.units
        ]

        self.output_size = self.units


    def build(self, input_shape):

        input_dim = int(input_shape[-1])

        # Bobot input

        self.W = self.add_weight(

            name="W",

            shape=(
                input_dim,
                4 * self.units
            ),

            initializer="glorot_uniform",

            trainable=True
        )

        # Bobot recurrent

        self.U = self.add_weight(

            name="U",

            shape=(
                self.units,
                4 * self.units
            ),

            initializer="orthogonal",

            trainable=True
        )

        # Bias

        self.b = self.add_weight(

            name="b",

            shape=(4 * self.units,),

            initializer="zeros",

            trainable=True
        )

        super().build(input_shape)


    def call(self, inputs, states):

        # Hidden state sebelumnya

        h_prev = states[0]

        # Cell state sebelumnya

        c_prev = states[1]


        # Operasi linear seluruh gate

        z = (
            tf.matmul(inputs, self.W)
            + tf.matmul(h_prev, self.U)
            + self.b
        )

        z_f, z_i, z_c, z_o = tf.split(
            z,
            4,
            axis=-1
        )


        # 1. Forget Gate

        f_t = tf.sigmoid(z_f)


        # 2. Input Gate

        i_t = tf.sigmoid(z_i)


        # 3. Candidate Cell State

        c_candidate = tf.tanh(z_c)


        # 4. Cell State

        c_t = (
            f_t * c_prev
            + i_t * c_candidate
        )


        # 5. Output Gate

        o_t = tf.sigmoid(z_o)


        # 6. Hidden State

        h_t = (
            o_t * tf.tanh(c_t)
        )

        return h_t, [h_t, c_t]


    def get_config(self):

        config = super().get_config()

        config.update({

            "units": self.units

        })

        return config
