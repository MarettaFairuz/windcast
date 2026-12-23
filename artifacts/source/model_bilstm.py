
# Arsitektur BiLSTM

import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers

from lstm_cell import LSTMCellScratch


def build_bilstm(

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


    # Forward LSTM

    h_forward = layers.RNN(

        LSTMCellScratch(units),

        return_sequences=False,

        go_backwards=False,

        name="forward_lstm"

    )(inputs)


    # Backward LSTM

    h_backward = layers.RNN(

        LSTMCellScratch(units),

        return_sequences=False,

        go_backwards=True,

        name="backward_lstm"

    )(inputs)


    # Penggabungan hidden state

    x = layers.Concatenate(

        axis=-1,

        name="concatenation"

    )([h_forward, h_backward])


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

        name="BiLSTM_Scratch"
    )


    # Compile model

    model.compile(

        optimizer=keras.optimizers.Adam(

            learning_rate=learning_rate

        ),

        loss="mse",

        metrics=["mae"]
    )

    return model
