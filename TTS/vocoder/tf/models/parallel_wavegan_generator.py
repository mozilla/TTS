import tensorflow as tf
from tensorflow.keras import layers
import numpy as np

from TTS.vocoder.tf.layers.parallel_wavegan import ResidualBlock
from TTS.vocoder.tf.layers.upsample import ConvUpsample
    
class ParallelWaveganGenerator(tf.keras.Model):
    def __init__(self, in_channels=1,
                 out_channels=1,
                 kernel_size=3,
                 num_res_blocks=30,
                 stacks=3,
                 res_channels=64,
                 gate_channels=128,
                 skip_channels=64,
                 aux_channels=80,
                 dropout=0.0,
                 bias = True,
                 use_weight_norm=True,
                 upsample_factors=[4,4,4,4],
                 inference_padding=2,
                 **kwargs):
        super().__init__(**kwargs)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.aux_channels = aux_channels
        self.num_res_blocks = num_res_blocks
        self.stacks = stacks
        self.kernel_size = kernel_size
        self.upsample_factors = upsample_factors
        self.upsample_scale = np.prod(upsample_factors)
        self.inference_padding = inference_padding
        self.use_weight_norm = use_weight_norm       
        
        assert num_res_blocks % stacks == 0
        layers_per_stack = num_res_blocks // stacks

        self.first_conv = layers.Conv1D(filters=res_channels,
                                        kernel_size=1,
                                        use_bias=True,
                                        name='first_conv')

        self.upsample_net = ConvUpsample(
            upsample_factors=upsample_factors)
        self.upsample_scale = np.prod(upsample_factors)
        
        self.residual_blocks = []
        for layer in range(num_res_blocks):
            dilation = 2 ** (layer % layers_per_stack)
            rb = ResidualBlock(
                kernel_size=kernel_size,
                res_channels=res_channels,
                gate_channels=gate_channels,
                skip_channels=skip_channels,
                aux_channels=aux_channels,
                dilation=dilation,
                dropout=dropout,
                bias=bias,
                name=f'conv_layers.{layer}'
            )
            self.residual_blocks.append(rb)
        
        self.post_relu1 = layers.ReLU()
        self.conv_post1 = layers.Conv1D(filters=skip_channels, kernel_size=1,
                                        padding='same', use_bias=True)
        self.post_relu2 = layers.ReLU()
        self.conv_post2 = layers.Conv1D(filters=out_channels, kernel_size=1,
                                        padding='same', use_bias=True)
        
    def call(self, c, training=False):
        batch = tf.shape(c)[0]
        t_in = tf.shape(c)[-1]
        t_out = t_in * self.upsample_scale
        x = tf.random.normal((batch, t_out ,1))

        if c is not None and  self.upsample_net is not None:
            c_up = self.upsample_net(c)  
            assert c_up.shape[1] == x.shape[
                1], f" [!] Upsampling scale does not match the expected output. {c_up.shape} vs {x.shape}"

        x = self.first_conv(x)
        skips = 0
        for rb in self.residual_blocks:
            x, s = rb(x, c_up, training=training)
            skips += s
        skips *= tf.math.sqrt(1.0 / float(self.num_res_blocks))
        x = skips
        x = self.post_relu1(x)
        x = self.conv_post1(x)
        x = self.post_relu2(x)
        x = self.conv_post2(x)
        return x

    def inference(self, c):
        c_padded = tf.pad(c, [[0,0], [self.inference_padding, self.inference_padding], [0,0]], mode='SYMMETRIC')
        return self.call(c_padded, training=False)
