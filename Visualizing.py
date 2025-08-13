import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
from PIL import Image, ImageTk
from Sub_Functions.Custom_layer import StructuralAttention
from keras.models import load_model
from keras.applications import VGG16
from keras.applications.vgg16 import preprocess_input
from keras.models import Model
from keras.preprocessing import image
import matplotlib.pyplot as plt

model = VGG16(weights='imagenet', include_top=False)
# extracting the output of the first last layer
model1 = Model(inputs=model.input, outputs=model.layers[1].output)


# ---------------------------
# Placeholder feature funcs
# Each must return a 2D array of shape (150, 150), dtype float32 or compatible.
# Replace bodies with actual implementations.
# ---------------------------

def deep_color_based_pattern(img):
    # img = cv2.resize(img, (224, 224))
    # img_array = image.img_to_array(img)
    img_array = np.array(img)
    img_batch = np.expand_dims(img_array, axis=0)
    img_preprocessed = preprocess_input(img_batch)

    features = model1.predict(img_preprocessed)

    # Take the 2nd channel (index 1) of the output feature map
    channel_2 = features[0, :, :, 1]

    # Normalize the channel for visualization and further processing
    channel_2_normalized = cv2.normalize(channel_2, None, 0, 255, cv2.NORM_MINMAX).astype('uint8')

    # Optional: Apply a basic color-based pattern method — e.g., enhance edges (local contrast)
    enhanced = cv2.equalizeHist(channel_2_normalized)  # Improves local contrast

    # Resize to 230x230
    # final_output = cv2.resize(enhanced, (150, 150))

    return enhanced


from keras.applications import ResNet101
from keras.models import Model
import cv2
from Sub_Functions.Structural_pattern import StructuralPattern

# loading the ResNet101 model
model2 = ResNet101(weights='imagenet', include_top=True)
# creating a new model with only the last layer of the ResNet101 model
model2 = Model(inputs=model2.input, outputs=model2.layers[1].output)


def Deep_Structural_Pattern(img):
    # resize the image to 224x224
    img = cv2.resize(img, (224, 224))
    # predicting the output of the last layer of the ResNet101 model
    input1 = np.expand_dims(img, axis=0)
    # output image
    output = model2.predict(input1)
    # squeezing to remove the batch size from the image
    output = np.squeeze(output)
    # creating instance of StructuralPattern class
    SP = StructuralPattern(output)
    # getting the structural pattern
    final_out = SP.get_structural_pattern()
    # returning the final output
    # final_out = cv2.resize(final_out, (150, 150))
    return final_out  # output shape 32,32


from keras.applications import ResNet152

model3 = ResNet152(weights="imagenet", include_top=True)
model3 = Model(inputs=model3.input, outputs=model3.layers[1].output)


def Resnet151(img):
    img = cv2.resize(img, (224, 224))
    img = np.expand_dims(img, axis=0)
    output = model3.predict(img)
    output = np.squeeze(output)
    final_out = output[:, :, 1]
    # final_out = cv2.resize(final_out, (150, 150))
    return final_out


from scipy.stats import skew


def Statistical_Green(img):
    # Load image and extract green channel
    green = img[:, :, 1].astype(np.float32)
    h, w = green.shape

    # Output map (same shape as green channel)
    output = np.zeros((h, w), dtype=np.float32)

    # Loop through each pixel
    for i in range(h):
        for j in range(w):
            try:
                # Extract 3x3 neighborhood
                window = green[i - 1:i + 2, j - 1:j + 2]

                if window.shape != (3, 3):
                    raise Exception("Edge")

                window_flat = window.flatten()

                # Compute statistical features
                mean_val = np.mean(window_flat)
                std_val = np.std(window_flat)
                skew_val = skew(window_flat)

                # Average of the three statistics
                average_stat = (mean_val + std_val + skew_val) / 3.0

                # Set as center pixel value
                output[i, j] = average_stat

            except:
                # For border pixels, keep the original green value
                output[i, j] = green[i, j]

    # Normalize to 0–255 for image display or model input
    output = cv2.normalize(output, None, 0, 255, cv2.NORM_MINMAX)
    output = output.astype(np.uint8)

    # Resize to desired output shape
    output_resized = cv2.resize(output, (150, 150))

    return output_resized  # Shape: (230, 230)


# -----------------------------
# GUI Application
# -----------------------------

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Simple Feature GUI")
        self.geometry("1100x750")
        self.minsize(900, 600)

        # State
        self.input_image = None
        self.display_thumbs = []  # Keep references to ImageTk objects

        # Layout
        self._build_top_controls()
        self._build_feature_buttons()
        self._build_image_grid()

    def _build_top_controls(self):
        top = tk.Frame(self, padx=10, pady=10)
        top.pack(side=tk.TOP, fill=tk.X)

        self.select_btn = tk.Button(top, text="Select Image", command=self.select_image, width=15)
        self.select_btn.pack(side=tk.LEFT)

        self.path_var = tk.StringVar(value="No image selected")
        self.path_label = tk.Label(top, textvariable=self.path_var, anchor="w")
        self.path_label.pack(side=tk.LEFT, padx=10, expand=True, fill=tk.X)

    def _build_feature_buttons(self):
        bar = tk.Frame(self, padx=10, pady=5)
        bar.pack(side=tk.TOP, fill=tk.X)

        btn_cfg = dict(width=12, height=2)

        self.btn_f1 = tk.Button(bar, text="Feature 1", command=lambda: self.run_feature(1), **btn_cfg)
        self.btn_f2 = tk.Button(bar, text="Feature 2", command=lambda: self.run_feature(2), **btn_cfg)
        self.btn_f3 = tk.Button(bar, text="Feature 3", command=lambda: self.run_feature(3), **btn_cfg)
        self.btn_f4 = tk.Button(bar, text="Feature 4", command=lambda: self.run_feature(4), **btn_cfg)

        for b in (self.btn_f1, self.btn_f2, self.btn_f3, self.btn_f4):
            b.pack(side=tk.LEFT, padx=5)

    def _build_image_grid(self):
        # Frame containing input and output images
        self.grid_frame = tk.Frame(self, padx=10, pady=10)
        self.grid_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Input image display
        inp_frame = tk.LabelFrame(self.grid_frame, text="Input Image", padx=5, pady=5)
        inp_frame.grid(row=0, column=0, columnspan=4, sticky="nsew", pady=(0, 10))
        self.input_canvas = tk.Label(inp_frame, text="No image", width=90, height=20, bg="#f0f0f0", anchor="center")
        self.input_canvas.pack(fill=tk.BOTH, expand=True)

        # Output image displays
        self.output_frames = []
        self.output_labels = []
        for i in range(4):
            out_frame = tk.LabelFrame(self.grid_frame, text="Feature {} Output".format(i + 1), padx=5, pady=5)
            out_frame.grid(row=1, column=i, sticky="nsew", padx=5)
            lbl = tk.Label(out_frame, text="Empty", width=24, height=16, bg="#f8f8f8", anchor="center")
            lbl.pack(fill=tk.BOTH, expand=True)
            self.output_frames.append(out_frame)
            self.output_labels.append(lbl)

        for c in range(4):
            self.grid_frame.columnconfigure(c, weight=1)
        self.grid_frame.rowconfigure(0, weight=2)
        self.grid_frame.rowconfigure(1, weight=3)

    def select_image(self):
        filetypes = [
            ("Image files", "*.png *.jpg *.jpeg *.bmp *.gif *.tiff"),
            ("All files", "*.*"),
        ]
        path = filedialog.askopenfilename(title="Select image", filetypes=filetypes)
        if not path:
            return
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            messagebox.showerror("Error", "Failed to open image:\n{}".format(e))
            return

        self.input_image = img
        self.path_var.set(path)
        self._show_image_on_label(img, self.input_canvas)
        self._clear_outputs()

    def _clear_outputs(self):
        for lbl in self.output_labels:
            lbl.config(image="", text="Empty")

    def run_feature(self, idx):
        if self.input_image is None:
            messagebox.showinfo("Info", "Please select an image first.")
            return

        # Feature functions mapping
        feature_funcs = {
            1: deep_color_based_pattern,
            2: Deep_Structural_Pattern,
            3: Resnet151,
            4: Statistical_Green,
        }
        func = feature_funcs.get(idx)
        if func is None:
            messagebox.showerror("Error", "Feature {} is not implemented.".format(idx))
            return

        try:
            result_img = func(self.input_image)
        except Exception as e:
            messagebox.showerror("Error", "Feature {} failed:\n{}".format(idx, e))
            return

        if result_img is None:
            messagebox.showwarning("Warning", "Feature {} returned no image.".format(idx))
            return

        output_label = self.output_labels[idx - 1]
        self._show_image_on_label(result_img, output_label)

    def _show_image_on_label(self, img, label):
        label.update_idletasks()
        width = max(label.winfo_width(), 200)
        height = max(label.winfo_height(), 200)
        resized = self._fit_image(img, (width, height))
        tk_img = ImageTk.PhotoImage(resized)

        self.display_thumbs.append(tk_img)  # Prevent garbage collection
        label.config(image=tk_img, text="")

    @staticmethod
    def _fit_image(img, size):
        img_copy = img.copy()
        from PIL import Image

        # If img is a NumPy array, convert it first
        if isinstance(img, np.ndarray):
            img_copy = Image.fromarray(img.copy())
        else:
            img_copy = img.copy()

        img_copy.thumbnail(size, Image.Resampling.LANCZOS)


if __name__ == "__main__":
    app = App()
    app.mainloop()

#