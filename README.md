# Biometric Palm-Based Attendance System

## Project Overview

The Biometric Palm-Based Attendance System is a Python-based project that uses palm recognition to identify registered users. It uses Computer Vision and Deep Learning techniques to extract unique features from palm images and compare them to recognize individuals.

The system uses a Convolutional Neural Network (CNN) with MobileNetV2 for feature extraction and palm recognition. It also uses cosine similarity to compare extracted features and identify the closest matching user.

## Features

- Palm image capture and preprocessing.
- Palm feature extraction using MobileNetV2.
- CNN-based palm recognition.
- Feature storage using CSV files.
- Palm matching using cosine similarity.
- Similarity threshold-based user identification.
- CNN feature map visualization.
- Model training using transfer learning and fine-tuning.
- Attendance records stored in CSV format.

## Technologies Used

- Python
- OpenCV
- TensorFlow / Keras
- MobileNetV2
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Project Structure

```text
Biometric-Palm-Attendance-System/
│
├── capture_palm.py
├── extract_features.py
├── feature_visualization.py
├── match_palm.py
├── train_palm_cnn.py
├── attendance.csv
├── features.csv
├── captured_images/
├── preprocessed_images/
├── dataset/
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone <your-github-repository-url>
cd Biometric-Palm-Attendance-System
```

### 2. Install Required Libraries

```bash
pip install opencv-python numpy pandas tensorflow scikit-learn matplotlib
```

## How the Project Works

### 1. Palm Image Capture

The `capture_palm.py` file loads a palm image, resizes it to 224 × 224 pixels, and saves it in the captured images directory.

### 2. Feature Extraction

The `extract_features.py` file uses MobileNetV2 to extract feature vectors from palm images.

The extracted features are normalized and stored in a CSV file for future matching.

### 3. Palm Recognition

The `match_palm.py` file compares the extracted features of a new palm image with previously registered users.

It uses cosine similarity to calculate similarity scores and identifies the best matching user based on a predefined threshold.

### 4. CNN Model Training

The `train_palm_cnn.py` file builds and trains a CNN model using MobileNetV2 transfer learning.

It includes:
- Data augmentation
- Global Average Pooling
- Batch Normalization
- Dropout
- L2 Regularization
- Fine-tuning

The trained model is saved as `palm_cnn.h5`.

### 5. Feature Visualization

The `feature_visualization.py` file displays intermediate CNN feature maps to understand how the MobileNetV2 model extracts visual patterns from palm images.

## Attendance Management

The `attendance.csv` file stores attendance-related information, including user IDs and timestamps.

## Future Enhancements

- Develop a user-friendly interface.
- Integrate real-time palm image capture.
- Automate attendance marking after successful recognition.
- Improve recognition accuracy using larger datasets.
- Add secure user registration and attendance management.

## Note

The files `extract_features.py` and `feature_visualization.py` depend on a module named `preprocess_palm.py`, which must be added to the project before running these scripts.

## Conclusion

This project demonstrates how Computer Vision and Deep Learning can be used for biometric palm recognition. By combining MobileNetV2 feature extraction and cosine similarity, the system provides an approach to identifying registered users through palm images.
