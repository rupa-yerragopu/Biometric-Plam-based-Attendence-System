import cv2
import numpy as np
import matplotlib.pyplot as plt

# CNN imports for deep feature visualization
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Model
from preprocess_palm import preprocess_palm


def visualize_feature_extraction(image_path):
    """
    Visualize deep learning (CNN) features for palm images.

    This version removes traditional digital image processing feature
    extractors (contours, ORB, LBP, etc.) and focuses purely on
    convolutional neural network representations.
    """
    # Read image (for display only)
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image at {image_path}")
        return

    original = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # ------------------------------------------------------------------
    # CNN-based feature visualization (convolution + pooling in action)
    # ------------------------------------------------------------------
    def show_cnn_features(img_path, max_channels=6):
        """
        Visualize intermediate CNN feature maps using MobileNetV2.

        Shows:
        - Convolution filters responding to palm lines and textures
        - Effect of pooling + non-linear activations
        """
        try:
            # Use minimal preprocessing for CNN
            processed, _, _ = preprocess_palm(img_path)  # grayscale palm region

            # Convert to RGB 3‑channel and resize for CNN input
            rgb = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
            rgb = cv2.resize(rgb, (224, 224))

            x = rgb.astype(np.float32)
            x = preprocess_input(x)
            x = np.expand_dims(x, axis=0)

            # Load pretrained MobileNetV2 backbone
            base_model = MobileNetV2(weights="imagenet", include_top=False)

            # Choose some convolutional blocks to visualize
            layer_names = ["block_1_expand", "block_3_expand", "block_6_expand"]
            outputs = [base_model.get_layer(name).output for name in layer_names]
            vis_model = Model(inputs=base_model.input, outputs=outputs)

            feature_maps = vis_model(x)

            # Plot feature maps
            num_layers = len(layer_names)
            plt.figure(figsize=(max_channels * 2.5, num_layers * 2.5))

            for i, (fm, lname) in enumerate(zip(feature_maps, layer_names), start=1):
                fm = fm[0]  # remove batch dim, shape: (H, W, C)
                num_channels = min(max_channels, fm.shape[-1])

                for ch in range(num_channels):
                    plt.subplot(num_layers, max_channels, (i - 1) * max_channels + ch + 1)
                    fmap = fm[:, :, ch]
                    fmap = (fmap - fmap.min()) / (fmap.max() - fmap.min() + 1e-8)
                    plt.imshow(fmap, cmap="viridis")
                    if ch == 0:
                        plt.ylabel(lname, fontsize=8)
                    plt.xticks([])
                    plt.yticks([])

            plt.suptitle("CNN Feature Maps (MobileNetV2) – Convolution + Pooling", fontsize=12)
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.show()

        except Exception as e:
            print(f"Warning: CNN feature visualization failed: {e}")

    # Show original image and then CNN feature maps
    plt.figure(figsize=(5, 5))
    plt.imshow(original)
    plt.title("Original Palm Image")
    plt.axis("off")
    plt.tight_layout()
    plt.show()

    show_cnn_features(image_path)


if __name__ == "__main__":
    # Example image from the new archive dataset
    image_path = "archive/palm_100/1591589300034.jpg"  # You can change this
    visualize_feature_extraction(image_path)