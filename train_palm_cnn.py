import os

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    GlobalAveragePooling2D,
    Dense,
    Dropout,
    BatchNormalization,
)
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.regularizers import l2


def build_palm_model(num_classes: int, input_shape=(224, 224, 3)) -> Model:
    """
    Build a CNN for palm recognition using transfer learning.

    Techniques used:
    - Convolution + pooling: provided by the MobileNetV2 backbone.
    - Activation functions: ReLU inside MobileNetV2, Softmax at the output.
    - Global Average Pooling (GAP): reduces params, prevents overfitting.
    - Batch Normalization: stabilizes & speeds up training.
    - Dropout: combats overfitting, useful for small datasets.
    - L2 regularization: additional regularization on the classification layer.
    """
    base_model = MobileNetV2(
        weights="imagenet", include_top=False, input_shape=input_shape
    )

    x = base_model.output
    x = GlobalAveragePooling2D(name="global_avg_pool")(x)  # GAP
    x = BatchNormalization(name="bn")(x)  # Batch Normalization
    x = Dropout(0.5, name="dropout")(x)  # Dropout for regularization

    outputs = Dense(
        num_classes,
        activation="softmax",
        kernel_regularizer=l2(1e-4),
        name="predictions",
    )(x)

    model = Model(inputs=base_model.input, outputs=outputs, name="PalmMobileNetV2")

    return model, base_model


def get_data_generators(
    data_dir: str,
    img_size=(224, 224),
    batch_size: int = 16,
    val_split: float = 0.2,
):
    """
    Create ImageDataGenerators with data augmentation.

    Techniques used:
    - Data augmentation: rotation, shift, zoom, flip, brightness.
    """
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        validation_split=val_split,
    )

    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=val_split)

    train_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
    )

    val_gen = test_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
    )

    return train_gen, val_gen


def train_palm_cnn(
    data_dir: str,
    output_model_path: str = "palm_cnn.h5",
    img_size=(224, 224),
    batch_size: int = 16,
    initial_epochs: int = 10,
    fine_tune_epochs: int = 10,
    fine_tune_at: int = 100,
):
    """
    Full training pipeline for a CNN-based palm recognition model.

    Uses:
    - Transfer learning from MobileNetV2.
    - Data augmentation.
    - Dropout, BatchNorm, L2 regularization.
    - Fine-tuning of deeper convolutional layers.
    """
    if not os.path.isdir(data_dir):
        raise ValueError(
            f"Data directory '{data_dir}' not found. "
            "Expected structure: data_dir/<user_id>/*.jpg"
        )

    # 1. Data generators with augmentation
    train_gen, val_gen = get_data_generators(
        data_dir=data_dir, img_size=img_size, batch_size=batch_size
    )

    num_classes = train_gen.num_classes

    # 2. Build model
    model, base_model = build_palm_model(num_classes=num_classes, input_shape=(*img_size, 3))

    # 3. Phase 1: Train only the top layers (transfer learning)
    for layer in base_model.layers:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    print("\n=== Phase 1: Training top classifier layers (frozen backbone) ===")
    model.fit(
        train_gen,
        epochs=initial_epochs,
        validation_data=val_gen,
    )

    # 4. Phase 2: Fine-tune deeper layers
    print("\n=== Phase 2: Fine-tuning deeper convolutional layers ===")
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    for layer in base_model.layers[fine_tune_at:]:
        layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        train_gen,
        epochs=fine_tune_epochs,
        validation_data=val_gen,
    )

    # 5. Save trained model
    model.save(output_model_path)
    print(f"\n✅ Trained palm CNN model saved to: {output_model_path}")

    # Optional: show class indices mapping
    print("\nClass indices (label mapping):")
    for cls_name, idx in train_gen.class_indices.items():
        print(f"{cls_name} -> {idx}")


if __name__ == "__main__":
    """
    Example usage:

    1. Organize your dataset as:
       dataset/
         user1/
           img1.jpg
           img2.jpg
         user2/
           img3.jpg
           ...

    2. Run:
       python train_palm_cnn.py
    """
    DATA_DIR = "dataset"  # change this to your dataset folder

    train_palm_cnn(
        data_dir=DATA_DIR,
        output_model_path="palm_cnn.h5",
        img_size=(224, 224),
        batch_size=16,
        initial_epochs=10,
        fine_tune_epochs=10,
        fine_tune_at=100,
    )


