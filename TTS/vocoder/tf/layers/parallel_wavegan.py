import tensorflow as tf
from tensorflow.keras import layers

class ResidualBlock(tf.keras.layers.Layer):
    def __init__(self,
                 kernel_size=3,
                 res_channels=64,
                 gate_channels=128,
                 skip_channels=64,
                 aux_channels=80,
                 dropout=0.0,
                 dilation=1,
                 use_causal_conv=False,
                 bias = True,
                 **kwargs):
        super(ResidualBlock, self).__init__(**kwargs)
        self.dropout = dropout
        if use_causal_conv:
            
            pad_left = (kernel_size - 1) * dilation
            pad_right = 0
        else:
            assert (kernel_size - 1) % 2 == 0, "kernel_size must be odd for symmetric padding"
            pad_left = pad_right = (kernel_size - 1) // 2 * dilation

        self.use_causal_conv = use_causal_conv

        self.pad = layers.ZeroPadding1D(padding=(pad_left, pad_right))
        self.conv = layers.Conv1D(
            filters=gate_channels,
            kernel_size=kernel_size,
            dilation_rate=dilation,
            padding='valid',
            use_bias=bias,
            name='conv'
        )
        if aux_channels > 0:
            self.conv1x1_aux = layers.Conv1D(
                filters=gate_channels,
                kernel_size=1,
                use_bias=False,
                name='conv1x1_aux'
            )
        else:
            self.conv1x1_aux = None
        
        self.conv1x1_out = layers.Conv1D(filters=res_channels,
                                         kernel_size=1,
                                         padding='same', use_bias=bias,name='conv1x1_out')
        self.conv1x1_skip = layers.Conv1D(filters=skip_channels, kernel_size=1,
                                          padding='same', use_bias=bias,name= 'conv1x1_skip')
        self.dropout = layers.Dropout(self.dropout)
        
    def call(self, x, c, training=False):

        residual = x

        x = self.dropout(x, training=training)
        x = self.pad(x)
        x = self.conv(x)

        x = x[:,:,:,:residual.size(-1)] if self.use_causal_conv else x
        split = tf.split(x, num_or_size_splits=2, axis=-1)  # tf uses channels-last
        xa, xb = split[0], split[1]
        
        if c is not None :
            assert self.conv1x1_aux is not None
            c_conv = self.conv1x1_aux(c)
            ca, cb = tf.split(c_conv, num_or_size_splits=2, axis=-1)
            xa = xa + ca
            xb = xb + cb
        
        x = tf.math.tanh(xa) * tf.math.sigmoid(xb)
        
        skip = self.conv1x1_skip(x)
        res_out = self.conv1x1_out(x)
        x = (res_out + residual) * 0.25
        return x, skip
    