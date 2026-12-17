import cv2
import os


def capture_palm(image_path, save_directory="captured_images", img_size=(224, 224)):
    """
    Simple utility to load a palm image, resize it to a CNN-friendly size,
    and save it. We avoid additional classical image processing and let
    the deep network handle feature extraction.
    """
    if not os.path.exists(image_path):
        print(f"❌ Error: Image not found: {image_path}")
        return None

    image = cv2.imread(image_path)
    if image is None:
        print("❌ Error: Failed to load image.")
        return None

    image = cv2.resize(image, img_size)

    os.makedirs(save_directory, exist_ok=True)
    user_id = os.path.basename(image_path).split(".")[0]
    saved_path = os.path.join(save_directory, f"{user_id}.jpg")
    cv2.imwrite(saved_path, image)
    print(f"✅ Saved: {saved_path}")
    return saved_path
