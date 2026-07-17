# Facial Recognition System

A facial detection and recognition system built using OpenCV's Haar Cascade classifier for face detection and the LBPH (Local Binary Patterns Histogram) algorithm for face recognition, trained on a custom dataset of 5 individuals.

## Project Overview

This project implements an end-to-end facial recognition pipeline:
1. Collects a custom dataset of face images for 5 people
2. Detects faces in each image using Haar Cascade
3. Preprocesses (crops, resizes, grayscales) detected faces
4. Trains an LBPH recognizer to identify each person
5. Evaluates the model on a held-out test set
6. Tests recognition on new, unseen photos

## Dataset

- **Type:** Custom dataset, self-collected via webcam capture in Google Colab (and/or manually uploaded images)
- **Classes:** 5 people
- **Images per person:** ~10 images (varied angle, expression, and lighting)
- **Total images:** ~50
- **Format:** JPG images organized into per-person folders

```
my_dataset/
├── person1/   (10 images)
├── person2/   (10 images)
├── person3/   (10 images)
├── person4/   (10 images)
└── person5/   (10 images)
```

### Preprocessing steps
- Convert each image to grayscale
- Detect the face region using Haar Cascade (`haarcascade_frontalface_default.xml`)
- Crop the detected face bounding box
- Resize all cropped faces to a fixed size (100x100 px)
- Assign an integer label per person, tracked in a label map

## Approach

- **Face Detection:** OpenCV Haar Cascade Classifier (`cv2.CascadeClassifier`)
- **Face Recognition:** OpenCV's LBPH Face Recognizer (`cv2.face.LBPHFaceRecognizer_create()`)
- LBPH was chosen because it performs well on small, custom datasets without requiring GPU training or large amounts of data, making it practical for a 50-image dataset.

## Steps to Run

1. Open `Facial_Recognition_Guvi.ipynb` in Google Colab
2. Run the setup cell to install dependencies:
   ```python
   !pip install opencv-contrib-python -q
   ```
   (Restart the runtime if prompted, then continue running cells in order)
3. Run the dataset creation cells to either:
   - Capture images via webcam directly in Colab, or
   - Upload your own images per person
4. Run the face detection cell to verify faces are being detected correctly
5. Run the preprocessing cell to build the `X` (faces) and `y` (labels) arrays
6. Run the train/test split and LBPH training cell
7. Run the evaluation cell to view accuracy, confusion matrix, and classification report
8. (Optional) Run the live test cell to capture a new photo and test recognition on it

## Results

- **Accuracy:** *(fill in your actual test accuracy here, e.g., 86.7%)*
- **Confusion Matrix:** Included in notebook output — shows which individuals were most frequently confused with one another
- **False Positives / False Negatives:** Derived from the classification report (precision/recall per class)
- Visual results include:
  - Sample detected and cropped faces
  - Side-by-side true label vs predicted label grid for test images
  - Confusion matrix heatmap

## Challenges Faced

- **Small dataset size:** With only ~10 images per person, the model has limited examples to generalize from, which can reduce accuracy compared to larger benchmark datasets.
- **Lighting and angle variation:** Inconsistent lighting between capture sessions led to occasional misclassifications.
- **Similar-looking individuals:** Some false positives occurred between people with similar facial structure or lighting conditions in their photos.

## Possible Improvements

- Collect more images per person (30-40) for better generalization
- Apply data augmentation (flips, brightness/contrast jitter, small rotations) to artificially expand the dataset
- Use a deep learning-based recognition approach (e.g., FaceNet, dlib's ResNet embeddings, or ArcFace) for higher accuracy on larger or more diverse datasets
- Standardize lighting/background conditions during data collection

## Tech Stack

- Python
- OpenCV (`opencv-contrib-python`)
- scikit-learn (train/test split, evaluation metrics)
- Matplotlib / Seaborn (visualization)
- Google Colab (development environment)

## Author

*(Your name here)*
