import tensorflow as tf
from tensorflow.keras import layers

class UpsampleNetwork(tf.keras.layers.Layer):
    def __init__(self,
                 upsample_factors,
                 nonlinear_activation=None,
                 nonlinear_activation_params={},
                 interpolate_mode="nearest",
                 freq_axis_kernel_size=1,
                 use_causal_conv=False,
                 **kwargs):
        super(UpsampleNetwork, self).__init__(**kwargs)
        self.use_causal_conv = use_causal_conv
        
        self.upsample_factors = upsample_factors
        self.nonlinear = nonlinear_activation
        self.nonlinear_params = nonlinear_activation_params or {}
        self.freq_axis_kernel_size = freq_axis_kernel_size
        self.use_causal_conv = use_causal_conv

        self.layers_list = []
        for scale in upsample_factors:
            self.layers_list.append(
                layers.UpSampling2D(size=(scale, 1), interpolation='nearest', data_format='channels_last')
            )
            assert (freq_axis_kernel_size - 1) % 2 == 0, "Not support even number freq axis kernel size."
            freq_axis_padding = (freq_axis_kernel_size - 1) // 2
            kernel_size = (freq_axis_kernel_size, scale * 2 + 1)

            if use_causal_conv:
                padding = (freq_axis_padding, scale * 2)
            else:
                padding = (freq_axis_padding, scale)
            self.layers_list.append(
                layers.Conv2D(1,kernel_size=kernel_size,
                              padding='same',
                              use_bias= False,
                              name='upsample_convolution'))

            if nonlinear_activation is not None:
                Activation = getattr(tf.keras.layers, nonlinear_activation)
                self.layers_list.append(Activation(**self.nonlinear_params))
    
    def call(self, c):

        c2d = c
        for  layer in self.layers_list:
            
            c2d = layer(c2d)
        c2d = tf.squeeze(c2d, -1)         
 
        return c2d
    
class ConvUpsample(tf.keras.layers.Layer):
    def __init__(self,
                 upsample_factors,
                 nonlinear_activation=None,
                 nonlinear_activation_params={},
                 interpolate_mode="nearest",
                 freq_axis_kernel_size=1,
                 aux_channels=80,
                 aux_context_window=0,
                 use_causal_conv=False,
                 **kwargs):
        super(ConvUpsample, self).__init__(**kwargs)
        self.aux_context_window = aux_context_window
        self.use_causal_conv = use_causal_conv and aux_context_window > 0

        kernel_size = aux_context_window + 1 if use_causal_conv else 2 * aux_context_window + 1
        self.conv_in = tf.keras.layers.Conv1D(
            filters=aux_channels,
            kernel_size= kernel_size,   
            use_bias=False,
            name = 'conv_in')

        self.upsample_net = UpsampleNetwork(
            upsample_factors=upsample_factors,
            nonlinear_activation=nonlinear_activation,
            nonlinear_activation_params=nonlinear_activation_params,
            interpolate_mode=interpolate_mode,
            freq_axis_kernel_size=freq_axis_kernel_size,
            use_causal_conv=use_causal_conv,
            name = 'upsample_net')

    def call(self, c):
        c2d = tf.transpose(c,[0,2,1]) 
        c2d = self.conv_in(c2d)       
        print(c2d.shape)       
        c2d = c2d[:,:, :-self.aux_context_window, :] if self.use_causal_conv else c2d
        c_upsampled = tf.expand_dims(c2d, axis=-1)
        return self.upsample_net(c_upsampled)