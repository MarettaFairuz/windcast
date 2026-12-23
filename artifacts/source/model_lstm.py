
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers

from lstm_cell import LSTMCellScratch


def build_lstm(

    input_shape,

    output_size=4,

    units=64,

    dropout_rate=0.2,

    learning_rate=0.001

):

    # Input sequence

    inputs = keras.Input(

        shape=input_shape,

        name="input_sequence"
    )


    # LSTM from scratch

    x = layers.RNN(

        LSTMCellScratch(units),

        return_sequences=False,

        name="lstm_scratch"

    )(inputs)


    # Dropout

    x = layers.Dropout(

        dropout_rate,

        name="dropout"

    )(x)


    # Output empat horizon

    outputs = layers.Dense(

        output_size,

        activation="linear",

        name="output_prediksi"

    )(x)


    # Membangun model

    model = keras.Model(

        inputs=inputs,

        outputs=outputs,

        name="LSTM_Scratch"
    )


    # Compile

    model.compile(

        optimizer=keras.optimizers.Adam(

            learning_rate=learning_rate

        ),

        loss="mse",

        metrics=["mae"]
    )

    return model
