from __future__ import print_function, division
from keras.datasets import mnist
from keras.layers import Input, Dense, Reshape, Flatten, Dropout, multiply
from keras.layers import BatchNormalization, Activation, Embedding, ZeroPadding2D
from keras.layers import LeakyReLU
from keras.layers import UpSampling2D, Conv2D
from keras.models import Sequential, Model
from keras.optimizers import Adam

import matplotlib.pyplot as plt

import numpy as np
from keras.layers import MaxPooling2D

import tensorflow as tf
from tensorflow.keras import layers, Model


class StructuralAttention(layers.Layer):
    def __init__(self, num_heads, embed_dim, mlp_dim):
        super(StructuralAttention, self).__init__()
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.mlp_dim = mlp_dim

        # Layer Normalization
        self.layer_norm = layers.LayerNormalization(epsilon=1e-6)

        # Multi-Head Self Attention
        self.multi_head_attention = layers.MultiHeadAttention(num_heads=self.num_heads, key_dim=self.embed_dim)

        # MLP (Feed-Forward Network)
        self.dense_1 = layers.Dense(self.mlp_dim, activation='relu')
        self.dense_2 = layers.Dense(self.embed_dim)  # Output is of the same dimension as input

    def call(self, inputs, scope, training=False):
        """
        Args:
            inputs: Tensor, the input tokens
            scope: Tensor, the scope for aggregation (either foreground or background)
            training: Bool, whether we are in training mode or not
        """
        # Step 1: Layer Normalization
        x = self.layer_norm(inputs)

        # Step 2: Multi-Head Self-Attention (MSA)
        # The attention is applied to the input sequence based on the scope (foreground or background)
        attention_output = self.multi_head_attention(query=x, value=x, key=x)

        # Step 3: Add skip connection (residual connection)
        attention_output = attention_output + inputs

        # Step 4: MLP Layer (Feed-forward Network)
        x = self.layer_norm(attention_output)
        mlp_output = self.dense_1(x)
        mlp_output = self.dense_2(mlp_output)

        # Step 5: Add skip connection again (final residual connection)
        output = mlp_output + attention_output

        return output


class ChannelAttention(layers.Layer):
    def __init__(self, channel, reduction=16):
        super(ChannelAttention, self).__init__()
        self.reduction = reduction

        self.maxpool = layers.GlobalAveragePooling2D()
        self.avgpool = layers.GlobalMaxPooling2D()

        self.dense1 = layers.Dense(channel // reduction, activation='relu', use_bias=False)
        self.dense2 = layers.Dense(channel, activation='sigmoid', use_bias=False)

    def call(self, inputs):
        # Global pooling (equivalent to adaptive pooling in PyTorch)
        max_result = self.maxpool(inputs)
        avg_result = self.avgpool(inputs)

        # Add extra dimensions for broadcasting
        max_result = layers.Reshape((1, 1, -1))(max_result)
        avg_result = layers.Reshape((1, 1, -1))(avg_result)

        # Apply the dense layers
        max_out = self.dense2(self.dense1(max_result))
        avg_out = self.dense2(self.dense1(avg_result))

        # Combine the results
        output = max_out + avg_out

        # Broadcast the output across the spatial dimensions
        return layers.Multiply()([inputs, output])


class SpatialAttention(layers.Layer):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = layers.Conv2D(1, kernel_size, padding='same', use_bias=False)
        self.sigmoid = layers.Activation('sigmoid')

    def call(self, inputs):
        # Perform max and average operations along the channel axis (axis=3 in TensorFlow)
        max_result = tf.reduce_max(inputs, axis=-1, keepdims=True)
        avg_result = tf.reduce_mean(inputs, axis=-1, keepdims=True)

        # Concatenate the results
        result = layers.Concatenate(axis=-1)([max_result, avg_result])

        # Apply the convolution layer
        output = self.conv(result)
        output = self.sigmoid(output)

        # Ensure the output is the same size as the input
        return layers.Multiply()([inputs, output])


from glob import glob

import cv2
import tensorflow as tf
import os
from termcolor import cprint
import numpy as np
from PIL import Image
from keras.models import *
from keras.layers import *
from tqdm import tqdm


class GAN:
    def __init__(self, training=True):
        self.dataset = None
        self.foldername = None
        # resolution of images
        self.GENERATE_SQUARE = 100  # 96x96
        self.IMAGE_CHANNELS = 3  # RGB
        # Preview images for viewing samples during training
        self.PREVIEW_ROWS = 4
        self.PREVIEW_COLS = 7
        self.PREVIEW_MARGIN = 16
        # Size vector to generate images from (noise vector)
        self.SEED_SIZE = 100
        self.OUTPUT_PATH = 'Models'
        self.EPOCHS = 10
        self.BATCH_SIZE = 32
        self.BUFFER_SIZE = 600
        self.training = training
        # defining losses
        self.cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)
        # defining optimizer
        self.generator_optimizer = tf.keras.optimizers.Adam(1.5e-4, 0.5)
        self.discriminator_optimizer = tf.keras.optimizers.Adam(1.5e-4, 0.5)

    def preprocess(self, img_arr):
        training_data = []
        for i in range(img_arr.shape[0]):
            image = cv2.resize(img_arr[i], (self.GENERATE_SQUARE, self.GENERATE_SQUARE))
            # im = image.convert('RGB')
            training_data.append(np.asarray(image))
        training_data = np.reshape(training_data,
                                   (-1, self.GENERATE_SQUARE, self.GENERATE_SQUARE, self.IMAGE_CHANNELS))
        training_data = training_data.astype(np.float32)
        training_data = training_data / 127.5 - 1.
        training_data = np.array(training_data)
        train_dataset = tf.data.Dataset.from_tensor_slices(training_data).shuffle(self.BUFFER_SIZE).batch(
            self.BATCH_SIZE)
        return train_dataset

    def Generator(self):
        noise = Input(shape=(self.SEED_SIZE,))

        x = Dense(6 * 6 * 256)(noise)
        x = Reshape((6, 6, 256))(x)  # (6,6,256)

        x = Conv2DTranspose(128, (5, 5), strides=(2, 2), padding="same")(x)  # (12,12,128)
        x = ReLU()(x)
        x = BatchNormalization()(x)

        # Structural Attention
        shape = tf.shape(x)
        B, H, W, C = shape[0], x.shape[1], x.shape[2], x.shape[3]  # H, W, C must be known statically here
        x_seq = Reshape((H * W, C))(x)
        x_seq = StructuralAttention(num_heads=4, embed_dim=C, mlp_dim=128)(x_seq, scope=None)
        x = Reshape((H, W, C))(x_seq)

        x = ChannelAttention(128)(x)
        x = SpatialAttention()(x)

        x = Conv2DTranspose(64, (5, 5), strides=(2, 2), padding="same")(x)  # (24,24,64)
        x = ReLU()(x)
        x = BatchNormalization()(x)

        x = Conv2DTranspose(64, (5, 5), strides=(2, 2), padding="same")(x)  # (48,48,64)
        x = ReLU()(x)
        x = BatchNormalization()(x)

        x = Conv2DTranspose(32, (5, 5), strides=(2, 2), padding="same")(x)  # (96,96,32)
        x = ReLU()(x)

        x = Conv2DTranspose(3, (5, 5), strides=(1, 1), padding="valid", activation="tanh")(x)  # (100,100,3)

        return Model(noise, x)

    @staticmethod
    def Discriminator():
        inp = Input(shape=(100, 100, 3))

        x = Conv2D(32, (5, 5), strides=(2, 2), padding="same")(inp)  # (50,50,32)
        x = LeakyReLU(0.2)(x)
        x = ChannelAttention(32)(x)
        x = SpatialAttention()(x)
        x = Dropout(0.3)(x)

        x = Conv2D(64, (5, 5), strides=(2, 2), padding="same")(x)  # (25,25,64)
        x = LeakyReLU(0.2)(x)
        x = Dropout(0.3)(x)
        x = BatchNormalization()(x)

        H, W, C = x.shape[1], x.shape[2], x.shape[3]
        x_seq = Reshape((H * W, C))(x)  # Reshape to sequence
        x_seq = StructuralAttention(num_heads=4, embed_dim=C, mlp_dim=128)(x_seq, scope=None)
        x = Reshape((H, W, C))(x_seq)

        x = Conv2D(64, (5, 5), strides=(2, 2), padding="same")(x)  # (13,13,64)
        x = LeakyReLU(0.2)(x)
        x = Dropout(0.3)(x)
        x = BatchNormalization()(x)

        x = Conv2D(128, (5, 5), strides=(2, 2), padding="same")(x)  # (7,7,128)
        x = LeakyReLU(0.2)(x)
        x = Dropout(0.3)(x)

        x = Flatten()(x)
        out = Dense(1, activation='sigmoid')(x)

        return Model(inputs=inp, outputs=out)

    def discriminator_loss(self, real_output, fake_output):
        real_loss = self.cross_entropy(tf.ones_like(real_output), real_output)
        fake_loss = self.cross_entropy(tf.zeros_like(fake_output), fake_output)
        total_loss = real_loss + fake_loss
        return total_loss

    def generator_loss(self, fake_output):
        return self.cross_entropy(tf.ones_like(fake_output), fake_output)

    def train_step(self, images):
        seed = tf.random.normal([self.BATCH_SIZE, self.SEED_SIZE])
        generator = self.Generator()
        discriminator = self.Discriminator()
        generator_ = self.Generator()
        discriminator_ = self.Discriminator()
        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            generated_images = generator(seed, training=True)
            real_output = discriminator(images, training=True)
            fake_output = discriminator(generated_images, training=True)

            gen_loss = self.generator_loss(fake_output)
            disc_loss = self.discriminator_loss(real_output, fake_output)
            gradients_of_generator = gen_tape.gradient(gen_loss,
                                                       generator.trainable_variables)  # calculating gradients of generator
            gradients_of_discriminator = disc_tape.gradient(disc_loss,
                                                            discriminator.trainable_variables)  # calculating gradients of discriminator
            self.generator_optimizer.apply_gradients(
                zip(gradients_of_generator, generator.trainable_variables))  # applying gradients with the optimizer
            self.discriminator_optimizer.apply_gradients(
                zip(gradients_of_discriminator,
                    discriminator.trainable_variables))  # applying gradients with the optimizer
        return gen_loss, disc_loss, generator

    def train(self, data, epochs):
        fixed_seed = np.random.normal(0, 1, (self.PREVIEW_ROWS * self.PREVIEW_COLS, self.SEED_SIZE))
        for epoch in range(epochs):
            gen_loss_list = []
            disc_loss_list = []
            for image_batch in data:
                gen_loss, disc_loss, generator = self.train_step(image_batch)
                gen_loss_list.append(gen_loss)
                disc_loss_list.append(disc_loss)
            g_loss = sum(gen_loss_list) / len(gen_loss_list)
            d_loss = sum(disc_loss_list) / len(disc_loss_list)
            cprint(f'[📈] Epoch {epoch + 1}/{self.EPOCHS}, GEN LOSS={g_loss},DISC LOSS={d_loss}  ', color='grey',
                   on_color='on_red')
        cprint('[✅] Completed Training.. ', color='grey', on_color='on_green')
        return generator

    def Image_aug(self, img_arr):
        img_arr_ = self.preprocess(img_arr)
        model = self.train(data=img_arr_, epochs=self.EPOCHS)
        return model


def HSAGAN(x, y):
    SEED_SIZE = 100
    unique_classes, class_counts = np.unique(y, return_counts=True)
    max_count = np.max(class_counts)

    new_images = [x]
    new_labels = [y]

    for cls, count in zip(unique_classes, class_counts):
        if count < max_count:
            n_samples = max_count - count
            index = np.where(y == cls)[0]
            images = x[index]

            # Train GAN on current class images
            model = GAN().Image_aug(images)
            gen_images = []

            for _ in tqdm(range(n_samples), desc=f"Generating for class {cls}"):
                noise = tf.random.normal([1, SEED_SIZE])
                generated_image = model(noise, training=False)
                generated_image = 0.5 * generated_image + 0.5
                generated_image = generated_image[0, :, :, :].numpy()
                generated_image = cv2.resize(generated_image, (x.shape[1], x.shape[2]))
                gen_images.append(generated_image)

            gen_images = np.array(gen_images)
            gen_labels = np.full(n_samples, cls)

            new_images.append(gen_images)
            new_labels.append(gen_labels)

    # Stack all the real and generated data
    final_x = np.vstack(new_images)
    final_y = np.hstack(new_labels)

    return final_x, final_y
