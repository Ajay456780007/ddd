# import cv2
# import tensorflow as tf
# from tensorflow.keras import layers, models
# import pandas as pd
# from sklearn.model_selection import train_test_split
# import numpy as np
# import shap
# import matplotlib.pyplot as plt
#
#
# # Load data
# train = np.load('data_loader/DB3/DB3_data.npy')
# target = np.load('data_loader/DB3/DB3_label.npy')
#
# # Train-test split
# X_train, X_test, y_train, y_test = train_test_split(train, target, test_size=0.2, random_state=42)
#
# # Resize images to (28, 28) and ensure they have 3 channels (RGB)
# X_train = np.array([cv2.resize(X_train[x], (28, 28)) for x in range(X_train.shape[0])])
# X_test = np.array([cv2.resize(X_test[x], (28, 28)) for x in range(X_test.shape[0])])
#
# # Convert to grayscale (single channel)
# X_train = np.array([cv2.cvtColor(X_train[x], cv2.COLOR_BGR2GRAY) for x in range(X_train.shape[0])])
# X_test = np.array([cv2.cvtColor(X_test[x], cv2.COLOR_BGR2GRAY) for x in range(X_test.shape[0])])
#
# # Ensure input shape is (28, 28, 1) for grayscale images
# X_train = X_train.reshape(-1, 28, 28, 1)
# X_test = X_test.reshape(-1, 28, 28, 1)
#
# # Convert labels to categorical (One-hot encoding)
# y_train = tf.keras.utils.to_categorical(y_train, 9)
# y_test = tf.keras.utils.to_categorical(y_test, 9)
#
# train = 0
# if train:
#     # Create CNN model for grayscale images (input_shape=(28, 28, 1))
#     model = models.Sequential([
#         layers.Conv2D(16, (5, 5), activation='relu', input_shape=(28, 28, 1)),
#         layers.MaxPooling2D(pool_size=(2, 2)),
#         layers.Conv2D(32, (5, 5), activation='relu'),
#         layers.MaxPooling2D(pool_size=(2, 2)),
#         layers.Flatten(),
#         layers.Dense(9, activation='softmax')
#     ])
#     # Compile the model
#     model.compile(optimizer='adam',
#                   loss='categorical_crossentropy',
#                   metrics=['accuracy'],
#                   run_eagerly=True)  # This enables eager execution
#     # Train the model
#     history = model.fit(X_train, y_train, epochs=100, batch_size=32, validation_data=(X_test, y_test), verbose=1)
#     model.save('trained_m.h5')
#     # Accuracy and loss during training
#     accuracy_list = history.history['accuracy']
#     loss_list = history.history['loss']
# else:
#     model = tf.keras.models.load_model('trained_m.h5')
#
# # -------------- work well ---
#
# # Step 1: Create a masker for image data. Use "blur" as the masking technique.
# masker_blur = shap.maskers.Image("blur(32,32)", X_test[0].shape)
#
# # Step 2: Create an explainer. Use the model for making predictions.
# # Output names represent class labels (e.g., 0, 1, 2 for multi-class classification).
# explainer = shap.Explainer(model, masker_blur, output_names=["Class 0", "Class 1", "Class 2", "Class 3", "Class 4", "Class 5", "Class 6", "Class 7", "Class 8"])
#
# # Step 3: Select an example from X_test to explain (you can choose any index, for example, the 399th image).
# # For now, let's select the first image for explanation.
# test_image = X_test[0:1]
#
# # Step 4: Get SHAP values for the chosen example.
# shap_values_ = explainer(test_image, max_evals=5000, batch_size=1)
#
# # Step 5: Visualize the SHAP values as an image plot.
# shap.image_plot(shap_values_, labels=["Class 0", "Class 1", "Class 2", "Class 3", "Class 4", "Class 5", "Class 6", "Class 7", "Class 8"])
#
# # Optionally, save the plot
# plt.savefig('shap_explainability.png', bbox_inches="tight", dpi=300)
# plt.pause(2)
# plt.close()
#
#
#
#
#
# import numpy as np
# import tensorflow as tf
# from tensorflow.keras.models import Model
# from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense
# from tensorflow.keras.datasets import cifar10
# from tensorflow.keras.utils import to_categorical
# import matplotlib.pyplot as plt
# import cv2
#
# # Load sample dataset (replace with your dataset)
# (x_train, y_train), (x_test, y_test) = cifar10.load_data()
# x_train, x_test = x_train / 255.0, x_test / 255.0  # Normalize
# y_train_cat = to_categorical(y_train)
# y_test_cat = to_categorical(y_test)
#
#
# # Simple CNN model
# def get_simple_cnn(input_shape=(32, 32, 3), num_classes=10):
#     input_layer = Input(shape=input_shape)
#     x = Conv2D(32, (3, 3), activation='relu', name='conv1')(input_layer)
#     x = MaxPooling2D((2, 2))(x)
#     x = Conv2D(64, (3, 3), activation='relu', name='conv2')(x)
#     x = MaxPooling2D((2, 2))(x)
#     x = Flatten()(x)
#     x = Dense(64, activation='relu')(x)
#     output = Dense(num_classes, activation='softmax')(x)
#
#     model = Model(inputs=input_layer, outputs=output)
#     return model
#
#
# model = get_simple_cnn()
# model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
# model.fit(x_train, y_train_cat, epochs=5, batch_size=64, validation_split=0.2)
#
#
# def make_gradcam_heatmap(model, img_array, last_conv_layer_name, pred_index=None):
#     grad_model = Model(
#         inputs=[model.inputs],
#         outputs=[model.get_layer(last_conv_layer_name).output, model.output]
#     )
#
#     with tf.GradientTape() as tape:
#         conv_outputs, predictions = grad_model(img_array)
#         if pred_index is None:
#             pred_index = tf.argmax(predictions[0])
#         class_channel = predictions[:, pred_index]
#
#     grads = tape.gradient(class_channel, conv_outputs)
#     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
#     conv_outputs = conv_outputs[0]
#
#     heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
#     heatmap = tf.squeeze(heatmap)
#
#     heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
#     return heatmap.numpy()
#
#
# def display_gradcam(model, image, label, last_conv_layer='conv2'):
#     img_array = np.expand_dims(image, axis=0)
#     heatmap = make_gradcam_heatmap(model, img_array, last_conv_layer)
#
#     heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
#     heatmap = np.uint8(255 * heatmap)
#
#     heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
#     superimposed_img = heatmap_color * 0.4 + (image * 255).astype(np.uint8)
#
#     plt.figure(figsize=(10, 4))
#     plt.suptitle(f"True label: {label}")
#     plt.subplot(1, 2, 1)
#     plt.title("Original")
#     plt.imshow(image)
#     plt.axis('off')
#
#     plt.subplot(1, 2, 2)
#     plt.title("Grad-CAM")
#     plt.imshow(superimposed_img)
#     plt.axis('off')
#     plt.show()
#
#
# # Pick an image from test set
# i = 0  # change index to try other samples
# test_image = x_test[i]
# true_label = y_test[i][0]
#
# display_gradcam(model, test_image, label=true_label, last_conv_layer='conv2')
#
#
# # To enable them in other operations, rebuild TensorFlow with the appropriate compiler flags.
# # Traceback (most recent call last):
# #   File "D:\Ajay\Veena Mittal P2\Proposed_model\Grad_cam_visual.py", line 94, in <module>
# #     result_img = grad_cam_on_image("../Saved_model/DB1_model.h5", image)
# #   File "D:\Ajay\Veena Mittal P2\Proposed_model\Grad_cam_visual.py", line 34, in grad_cam_on_image
# #     preds = model.predict(input_img)
# #   File "C:\Users\skill\AppData\Local\Programs\Python\Python39\lib\site-packages\keras\utils\traceback_utils.py", line 67, in error_handler
# #     raise e.with_traceback(filtered_tb) from None
# #   File "C:\Users\skill\AppData\Local\Temp\__autograph_generated_file3r177wxb.py", line 15, in tf__predict_function
# #     retval_ = ag__.converted_call(ag__.ld(step_function), (ag__.ld(self), ag__.ld(iterator)), None, fscope)
# # ValueError: in user code:
# #
# #     File "C:\Users\skill\AppData\Local\Programs\Python\Python39\lib\site-packages\keras\engine\training.py", line 1845, in predict_function  *
# #         return step_function(self, iterator)
# #     File "C:\Users\skill\AppData\Local\Programs\Python\Python39\lib\site-packages\keras\engine\training.py", line 1834, in step_function  **
# #         outputs = model.distribute_strategy.run(run_step, args=(data,))
# #     File "C:\Users\skill\AppData\Local\Programs\Python\Python39\lib\site-packages\keras\engine\training.py", line 1823, in run_step  **
# #         outputs = model.predict_step(data)
# #     File "C:\Users\skill\AppData\Local\Programs\Python\Python39\lib\site-packages\keras\engine\training.py", line 1791, in predict_step
# #         return self(x, training=False)
# #     File "C:\Users\skill\AppData\Local\Programs\Python\Python39\lib\site-packages\keras\utils\traceback_utils.py", line 67, in error_handler
# #         raise e.with_traceback(filtered_tb) from None
# #     File "C:\Users\skill\AppData\Local\Programs\Python\Python39\lib\site-packages\keras\engine\input_spec.py", line 264, in assert_input_compatibility
# #         raise ValueError(f'Input {input_index} of layer "{layer_name}" is '
# #
# #     ValueError: Input 0 of layer "model_3" is incompatible with the layer: expected shape=(None, 150, 150, 4), found shape=(None, 300, 300, 3)
# #
# #
# # Process finished with exit code 1
# # i am using the grad cam code bu tthe model is trained on 4 channels where each channel is each feature so when i am giving the model a new image whether i need to extract
# # the features from the image or not. so it becomes 4 channels

import pandas as pd
import matplotlib.pyplot as plt

# Replace 'your_DB_name' with the actual DB name or variable
DB = "DB3"
csv_path = f"Results/{DB}/PRC/precision_recall_values.csv"

# Load the data
df = pd.read_csv(csv_path)

# Plot
plt.figure(figsize=(10, 6))

# Group by model name and plot each curve
for model_name, group in df.groupby("Model"):
    plt.plot(group["Recall"], group["Precision"], label=model_name)

# Formatting the plot
plt.title(f"Precision-Recall Curve for {DB}", fontweight='bold', fontsize=18)
plt.xlabel("Recall", fontweight='bold', fontsize=16)
plt.ylabel("Precision", fontweight='bold', fontsize=16)
plt.xticks(fontweight='bold')
plt.yticks(fontweight='bold')
legend_properties = {'weight': 'bold', 'size': 12}
plt.legend(loc='lower right', prop=legend_properties, ncol=2)
plt.grid(True)
plt.tight_layout()
plt.show()
