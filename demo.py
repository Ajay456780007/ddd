import numpy as np
import matplotlib.pyplot as plt
from Feature_Extraction.ROI import ROI_Extraction
import cv2
img=cv2.imread('Dataset/DB2/Rice Leaf Diseases Dataset/rice leaf diseases dataset/rice leaf diseases dataset/Bacterialblight/BACTERAILBLIGHT3_168.jpg')
roi=ROI_Extraction(img)
plt.subplot(2,1,1)
plt.title("original image")
plt.imshow(img)
plt.subplot(2,1,2)
plt.title("ROI")
plt.imshow(roi)
plt.show()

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
        # generator network
        generator = Sequential([
            Dense(6 * 6 * 256, input_shape=[self.SEED_SIZE]),
            Reshape([6, 6, 256]),
            Conv2DTranspose(64, (5, 5), (2, 2), padding="same"),
            ReLU(),
            BatchNormalization(),
            Conv2DTranspose(32, (5, 5), (2, 2), padding="same"),
            ReLU(),
            BatchNormalization(),
            Conv2DTranspose(32, (5, 5), (2, 2), padding="same"),
            ReLU(),
            Conv2DTranspose(3, (5, 5), (2, 2), padding="same", activation="tanh"),
        ])

        return generator

    @staticmethod
    def Discriminator():
        # discriminator network
        discriminator = Sequential([
            Conv2D(32, (5, 5), (2, 2), padding="same", input_shape=[96, 96, 3]),
            LeakyReLU(0.2),
            Dropout(0.3),
            Conv2D(64, (5, 5), (2, 2), padding="same"),
            LeakyReLU(0.2),
            Dropout(0.3),
            BatchNormalization(),
            Conv2D(64, (5, 5), (2, 2), padding="same"),
            LeakyReLU(0.2),
            Dropout(0.3),
            BatchNormalization(),
            Conv2D(128, (5, 5), (2, 2), padding="same"),
            LeakyReLU(0.2),
            Dropout(0.3),
            Flatten(),
            Dense(1, activation='sigmoid')
        ])

        return discriminator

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
            cprint(f'[⁉️] Epoch {epoch + 1}/{self.EPOCHS}, GEN LOSS={g_loss},DISC LOSS={d_loss}  ', color='grey',
                   on_color='on_cyan')
        cprint('[✅] Completed Training.. ', color='grey', on_color='on_green')
        return generator

    def Image_aug(self, img_arr):
        img_arr_ = self.preprocess(img_arr)
        model = self.train(data=img_arr_, epochs=self.EPOCHS)
        return model


def GAN_(x, y):
    SEED_SIZE = 100

    def Generate_samples(model, no_samples):
        gen_images = list()
        for i in tqdm(range(no_samples), bar_format="{percentage:3.0f}%|{bar} [{elapsed}<{remaining}, {rate_fmt}]"):
            # Generate random noise for image generation
            noise = tf.random.normal([1, SEED_SIZE])
            # Generate an image using the trained augmentation model
            generated_image = model(noise, training=False)
            # Normalize the generated image
            generated_image = 0.5 * generated_image + 0.5
            generated_image = generated_image[0, :, :, :]
            generated_image = np.asarray(generated_image)
            gen_images.append(generated_image)
        gen_images = [cv2.resize(xx, (x.shape[1], x.shape[1])) for xx in gen_images]
        return gen_images

    all = np.unique(y)
    counts = np.unique(y, return_counts=True)
    if counts[1][0] > counts[1][1]:
        n_samples = counts[1][0] - counts[1][1]
        index = np.where(counts[0][1] == y)[0]
        images = x[index]
        model = GAN().Image_aug(images)
        gen_sa = Generate_samples(model, n_samples)
        labels = np.ones(n_samples, dtype=float)

    else:
        n_samples = counts[1][1] - counts[1][0]
        index = np.where(counts[0][0] == y)[0]
        images = x[index]
        model = GAN().Image_aug(images)
        gen_sa = Generate_samples(model, n_samples)
        labels = np.zeros(n_samples, dtype=float)

    n_x = np.vstack((x, np.array(gen_sa)))
    n_y = np.hstack((y, labels))
    return n_x, n_y

