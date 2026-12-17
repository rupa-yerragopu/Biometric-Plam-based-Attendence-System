import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from extract_features import PalmFeatureExtractor
import cv2


def compute_similarity(features1, features2):
    """
    Compute similarity between two CNN embeddings.

    We primarily use cosine similarity (range [-1, 1]),
    then map it to [0, 1] for easier interpretation.
    """
    if features1 is None or features2 is None:
        return 0.0

    # Ensure features are 2D for sklearn
    f1 = features1.reshape(1, -1)
    f2 = features2.reshape(1, -1)

    cos_sim = cosine_similarity(f1, f2)[0][0]  # in [-1, 1]

    # Map cosine similarity to [0, 1]
    sim_01 = (cos_sim + 1.0) / 2.0
    return float(sim_01)

def match_palm(input_image_path, feature_file="features.csv", similarity_threshold=0.80):
    """
    Match palm image with registered users using balanced criteria
    """
    try:
        # Extract CNN features from input image
        extractor = PalmFeatureExtractor()
        input_features = extractor.extract_features(input_image_path)
        
        if input_features is None:
            raise ValueError("Could not extract features from input image")
        
        # Load stored features
        try:
            df = pd.read_csv(feature_file)
        except FileNotFoundError:
            print("❌ Error: features.csv not found")
            return None, None
            
        similarities = []
        
        # Compare with each stored feature
        for _, row in df.iterrows():
            user_id = row['user_id']
            stored_features = row.iloc[1:].values.astype(np.float64)

            # Skip rows with mismatched feature length (e.g., from an old version)
            if stored_features.shape[0] != input_features.shape[0]:
                continue

            # Compute similarity between CNN embeddings
            similarity = compute_similarity(input_features, stored_features)
            similarities.append((user_id, similarity))
        
        # Sort similarities
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        if not similarities:
            return None, None
            
        best_match = similarities[0]
        
        # If only one user is registered
        if len(similarities) == 1:
            if best_match[1] >= similarity_threshold:
                print(f"✅ Match found: {best_match[0]}")
                print(f"Similarity: {best_match[1]:.4f}")
                return best_match[0], best_match[1]
            return None, best_match[1]
        
        # If multiple users are registered
        second_best = similarities[1]
        relative_difference = (best_match[1] - second_best[1]) / best_match[1]
        
        # Adaptive threshold based on similarity score
        confidence_threshold = 0.05  # Base confidence threshold
        if best_match[1] > 0.95:    # If similarity is very high
            confidence_threshold = 0.02  # Lower confidence requirement
        
        if (best_match[1] >= similarity_threshold and 
            relative_difference >= confidence_threshold):
            
            print(f"✅ Match found: {best_match[0]}")
            print(f"Similarity: {best_match[1]:.4f}")
            print(f"Relative difference: {relative_difference:.4f}")
            return best_match[0], best_match[1]
        else:
            print(f"❌ No confident match found")
            print(f"Best similarity: {best_match[1]:.4f}")
            if best_match[1] < similarity_threshold:
                print("Reason: Similarity below threshold")
            else:
                print("Reason: Not enough distinction between best matches")
            return None, best_match[1]
            
    except Exception as e:
        print(f"❌ Error during matching: {str(e)}")
        return None, None

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python match_palm.py <input_image_path>")
        sys.exit(1)
        
    input_image_path = sys.argv[1]
    match_palm(input_image_path)
