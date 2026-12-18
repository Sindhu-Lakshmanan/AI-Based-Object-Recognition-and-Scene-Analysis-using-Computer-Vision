

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import os
from PIL import Image
from ultralytics import YOLO

# -------------------------------
# PROJECT CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="AI Object Recognition System",
    page_icon="🤖",
    layout="wide"
)

PROJECT_PATH = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    PROJECT_PATH, "Models", "mobilenetv2_best.keras"
)

YOLO_PATH = os.path.join(
    PROJECT_PATH,
    "Results",
    "YOLO11n_Fine_Tuned",
    "weights",
    "best.pt"
)

RESULTS_PATH = os.path.join(PROJECT_PATH, "Results")

CLASS_NAMES = [
    "backpack", "book", "bottle", "bowl",
    "cell_phone", "chair", "cup",
    "keyboard", "laptop", "tv"
]

# -------------------------------
# LOAD MODELS
# -------------------------------

@st.cache_resource
def load_classifier():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_resource
def load_detector():
    return YOLO(YOLO_PATH)


# -------------------------------
# SIDEBAR
# -------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Home",
        "Dataset EDA",
        "Image Classification",
        "Object Detection",
        "Object Counting",
        "Grad-CAM",
        "Model Comparison"
    ]
)

# -------------------------------
# HOME
# -------------------------------

if page == "Home":

    st.title("AI-Based Intelligent Object Recognition")
    st.subheader(
        "Detection and Scene Analysis System Using Computer Vision"
    )

    st.write("""
    This project uses deep learning and computer vision
    techniques to recognize, detect and analyze objects
    in images.
    """)

    st.markdown("""
    ### Project Features

    - Image classification using MobileNetV2.
    - Custom CNN classification model.
    - Object detection using YOLO11n.
    - Multiple object detection.
    - Object counting.
    - Grad-CAM explainability.
    - Model performance comparison.

    ### Dataset

    MS COCO 2017 dataset.

    ### Object Categories

    Backpack, Book, Bottle, Bowl, Cell Phone,
    Chair, Cup, Keyboard, Laptop and TV.
    """)

# -------------------------------
# DATASET EDA
# -------------------------------

elif page == "Dataset EDA":

    st.title("Exploratory Data Analysis")

    eda_images = {
        "Category Distribution": "category_distribution.png",
        "Image Dimensions": "image_dimensions.png",
        "Aspect Ratio Distribution": "aspect_ratio_distribution.png",
        "Objects per Image": "objects_per_image.png",
        "Ground Truth Bounding Boxes": "ground_truth_bounding_boxes.png",
        "Augmentation Comparison": "augmentation_comparison.png"
    }

    for title, filename in eda_images.items():

        st.subheader(title)

        image_path = os.path.join(RESULTS_PATH, filename)

        if os.path.exists(image_path):
            st.image(image_path, use_container_width=True)
        else:
            st.warning(f"{filename} not found.")

# -------------------------------
# IMAGE CLASSIFICATION
# -------------------------------

elif page == "Image Classification":

    st.title("Image Classification")

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(image, caption="Uploaded Image",
                 use_container_width=True)

        if st.button("Classify Image"):

            if not os.path.exists(MODEL_PATH):
                st.error("MobileNetV2 model file not found.")
            else:

                model = load_classifier()

                resized_image = image.resize((160, 160))

                image_array = np.array(
                    resized_image, dtype=np.float32
                )

                image_array = np.expand_dims(
                    image_array, axis=0
                )

                predictions = model.predict(
                    image_array, verbose=0
                )

                predicted_index = np.argmax(predictions[0])

                predicted_class = CLASS_NAMES[predicted_index]

                confidence = predictions[0][predicted_index] * 100

                st.success(
                    f"Predicted Category: {predicted_class}"
                )

                st.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
                )

                probability_df = pd.DataFrame({
                    "Category": CLASS_NAMES,
                    "Probability (%)": predictions[0] * 100
                })

                st.dataframe(
                    probability_df.sort_values(
                        "Probability (%)", ascending=False
                    ),
                    use_container_width=True
                )

# -------------------------------
# OBJECT DETECTION
# -------------------------------

elif page == "Object Detection":

    st.title("Object Detection Using YOLO11n")

    uploaded_file = st.file_uploader(
        "Upload an image for object detection",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(image, caption="Original Image",
                 use_container_width=True)

        confidence_threshold = st.slider(
            "Confidence Threshold",
            0.10, 0.90, 0.25
        )

        if st.button("Detect Objects"):

            if not os.path.exists(YOLO_PATH):
                st.error("YOLO model file not found.")
            else:

                detector = load_detector()

                results = detector.predict(
                    image,
                    conf=confidence_threshold,
                    verbose=False
                )

                result = results[0]

                annotated_image = result.plot()

                st.image(
                    annotated_image[:, :, ::-1],
                    caption="Detected Objects",
                    use_container_width=True
                )

                detection_data = []

                for box in result.boxes:

                    class_id = int(box.cls[0])

                    detection_data.append({
                        "Object": CLASS_NAMES[class_id],
                        "Confidence": round(
                            float(box.conf[0]), 4
                        )
                    })

                if detection_data:

                    detection_df = pd.DataFrame(detection_data)

                    st.subheader("Detection Results")

                    st.dataframe(
                        detection_df,
                        use_container_width=True
                    )

                    st.download_button(
                        "Download Detection Results CSV",
                        detection_df.to_csv(index=False),
                        file_name="detection_results.csv",
                        mime="text/csv"
                    )

                else:
                    st.warning("No objects detected.")

# -------------------------------
# OBJECT COUNTING
# -------------------------------

elif page == "Object Counting":

    st.title("Object Counting")

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        if st.button("Count Objects"):

            if not os.path.exists(YOLO_PATH):
                st.error("YOLO model file not found.")
            else:

                detector = load_detector()

                results = detector.predict(
                    image, conf=0.25, verbose=False
                )

                result = results[0]

                counts = {}

                for box in result.boxes:

                    class_id = int(box.cls[0])

                    object_name = CLASS_NAMES[class_id]

                    counts[object_name] = (
                        counts.get(object_name, 0) + 1
                    )

                total_objects = sum(counts.values())

                st.metric("Total Objects Detected", total_objects)

                if counts:

                    count_df = pd.DataFrame(
                        list(counts.items()),
                        columns=["Object", "Count"]
                    )

                    st.bar_chart(
                        count_df.set_index("Object")
                    )

                    st.dataframe(count_df)

                    st.download_button(
                        "Download Object Counts",
                        count_df.to_csv(index=False),
                        file_name="object_counts.csv",
                        mime="text/csv"
                    )

                else:
                    st.warning("No objects detected.")

# -------------------------------
# GRAD-CAM
# -------------------------------

elif page == "Grad-CAM":

    st.title("Explainable AI - Grad-CAM")

    st.write("""
    Grad-CAM highlights image regions that contribute
    to the classification model's prediction.
    """)

    gradcam_path = os.path.join(
        RESULTS_PATH, "gradcam_backpack.png"
    )

    if os.path.exists(gradcam_path):

        st.image(
            gradcam_path,
            caption="Grad-CAM Visualization",
            use_container_width=True
        )

    else:
        st.warning("Grad-CAM visualization not found.")

# -------------------------------
# MODEL COMPARISON
# -------------------------------

elif page == "Model Comparison":

    st.title("Model Performance Comparison")

    comparison_path = os.path.join(
        RESULTS_PATH, "model_comparison.csv"
    )

    if os.path.exists(comparison_path):

        comparison_df = pd.read_csv(comparison_path)

        st.dataframe(
            comparison_df,
            use_container_width=True
        )

    else:
        st.warning("Model comparison CSV not found.")

    st.subheader("Classification Reports")

    for filename in [
        "cnn_classification_report.csv",
        "mobilenetv2_classification_report.csv"
    ]:

        report_path = os.path.join(
            RESULTS_PATH, filename
        )

        if os.path.exists(report_path):

            st.write(filename)

            st.dataframe(
                pd.read_csv(report_path),
                use_container_width=True
            )

    st.subheader("YOLO Detection Metrics")

    yolo_metrics_path = os.path.join(
        RESULTS_PATH, "yolo_final_test_metrics.csv"
    )

    if os.path.exists(yolo_metrics_path):

        st.dataframe(
            pd.read_csv(yolo_metrics_path),
            use_container_width=True
        )

    else:
        st.warning("YOLO evaluation metrics not found.")

