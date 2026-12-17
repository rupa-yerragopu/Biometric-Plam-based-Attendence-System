import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from preprocess_palm import preprocess_palm

# TensorFlow / Keras imports for CNN-based feature extraction
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


class PalmFeatureExtractor:
    """
    CNN-based feature extractor using a pretrained MobileNetV2 backbone.

    The CNN converts each palm image into a fixed-length embedding (feature vector),
    which is then used for similarity-based matching.
    """

    def __init__(self, img_size=(224, 224)):
        self.img_size = img_size

        # Load a pretrained CNN (ImageNet weights) without the top classification layer
        self.base_model = MobileNetV2(
            weights="imagenet",
            include_top=False,
            pooling="avg",  # Global average pooling to get a 1D embedding
        )

    def _prepare_image(self, image_path: str) -> np.ndarray:
        """
        Load image, run palm preprocessing, then adapt for CNN input.
        """
        # Use existing preprocessing to isolate and enhance the palm region
        processed, _, _ = preprocess_palm(image_path)

        # processed is grayscale; convert to RGB (3 channels) for CNN
        rgb = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
        rgb = cv2.resize(rgb, self.img_size)

        # Convert to float32 and apply MobileNetV2 preprocessing
        x = rgb.astype(np.float32)
        x = preprocess_input(x)
        x = np.expand_dims(x, axis=0)  # Add batch dimension
        return x

    def extract_features(self, image_path: str) -> np.ndarray:
        """
        Extract CNN embedding for a palm image.
        """
        try:
            x = self._prepare_image(image_path)

            # Forward pass through CNN to get embedding
            features = self.base_model(x).numpy().flatten()

            # Normalize feature vector for similarity comparisons
            features = features / (np.linalg.norm(features) + 1e-7)
            return features

        except Exception as e:
            print(f"Error in CNN feature extraction: {str(e)}")
            return None


def extract_and_save_features(image_path, user_id, feature_file="features.csv"):
    """
    Process image, extract features and save to CSV
    """
    try:
        # Create necessary directories
        Path("preprocessed_images").mkdir(exist_ok=True)
        
        # Extract features
        extractor = PalmFeatureExtractor()
        features = extractor.extract_features(image_path)
        
        if features is None:
            raise ValueError("Could not extract features from the image")
        
        # Save preprocessed image
        processed, _, _ = preprocess_palm(image_path)
        preprocessed_path = f"preprocessed_images/{user_id}_processed.jpg"
        cv2.imwrite(preprocessed_path, processed)
        print(f"✅ Preprocessed image saved: {preprocessed_path}")
        
        # Create feature columns
        columns = ['user_id'] + [f'feature_{i}' for i in range(len(features))]
        
        # Create feature row
        feature_row = [user_id] + features.tolist()
        
        # Create or update DataFrame
        if Path(feature_file).exists():
            try:
                df = pd.read_csv(feature_file)
                if 'user_id' not in df.columns:
                    # If file exists but has wrong format, create new DataFrame
                    df = pd.DataFrame([feature_row], columns=columns)
                else:
                    # Update existing entry or append new one
                    if user_id in df['user_id'].values:
                        df.loc[df['user_id'] == user_id] = feature_row
                    else:
                        new_df = pd.DataFrame([feature_row], columns=columns)
                        df = pd.concat([df, new_df], ignore_index=True)
            except pd.errors.EmptyDataError:
                # If file is empty, create new DataFrame
                df = pd.DataFrame([feature_row], columns=columns)
        else:
            # Create new DataFrame
            df = pd.DataFrame([feature_row], columns=columns)
            
        # Save to CSV
        df.to_csv(feature_file, index=False)
        print(f"✅ Features saved to {feature_file}")
        return True
        
    except Exception as e:
        print(f"❌ Error processing {image_path}: {str(e)}")
        return False

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python extract_features.py <image_path> <user_id>")
        sys.exit(1)
        
    image_path = sys.argv[1]
    user_id = sys.argv[2]
    
    if extract_and_save_features(image_path, user_id):
        print("✅ Features extracted and saved successfully")
    else:
        print("❌ Failed to extract features")
