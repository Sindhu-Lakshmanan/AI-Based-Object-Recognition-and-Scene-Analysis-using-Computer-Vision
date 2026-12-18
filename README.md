# AI-Based Intelligent Object Recognition, Detection and Scene Analysis System

## Project Overview
This project develops an AI-powered Computer Vision system for object classification, object detection, and object counting using the MS COCO 2017 dataset.

The system combines deep learning and transfer learning techniques to recognize objects in images, detect their locations, count objects, and visualize model predictions.

## Objectives
- Perform image classification using a Custom CNN.
- Improve classification performance using MobileNetV2 transfer learning.
- Detect multiple objects using YOLO11n.
- Perform object counting.
- Apply Grad-CAM for model explainability.
- Develop an interactive application using Streamlit.

## Dataset
**Dataset:** MS COCO 2017

A selected subset of 10 object categories was used:

1. Backpack
2. Book
3. Bottle
4. Bowl
5. Cell Phone
6. Chair
7. Cup
8. Keyboard
9. Laptop
10. TV

Dataset split:
- Training: 8,000 images
- Validation: 823 images
- Testing: 823 images

The original dataset is not included in this repository.

## Technologies Used
- Python
- TensorFlow / Keras
- OpenCV
- YOLO11n
- MobileNetV2
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit
- Google Colab

## Models Implemented

### 1. Custom CNN
A custom Convolutional Neural Network was developed for image classification.

### 2. MobileNetV2
Transfer learning using the pretrained MobileNetV2 architecture was implemented to improve classification performance.

### 3. YOLO11n
A pretrained YOLO11n model was fine-tuned for detecting the selected 10 object categories.

## Model Evaluation

### Image Classification
MobileNetV2 achieved approximately 72% test accuracy in the recorded evaluation.

### Object Detection
YOLO11n fine-tuned model achieved the following test results:
