
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import time

from PIL import Image
from ultralytics import YOLO
from io import BytesIO


st.set_page_config(
    page_title="Robot Vision Application",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Robot Vision - Object Detection")
st.write("Upload an image and select an object detection algorithm.")


@st.cache_resource
def load_yolo():
    return YOLO("yolov8n.pt")


@st.cache_resource
def load_haar():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )


@st.cache_resource
def load_hog():
    detector = cv2.HOGDescriptor()
    detector.setSVMDetector(
        cv2.HOGDescriptor_getDefaultPeopleDetector()
    )
    return detector


uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "bmp"]
)

algorithm = st.selectbox(
    "Select Detection Algorithm",
    ["YOLO", "Haar Cascade", "HOG + SVM"]
)

confidence = 0.5

if algorithm == "YOLO":
    confidence = st.slider(
        "Confidence Threshold",
        0.0, 1.0, 0.5, 0.05
    )


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    original = np.array(image)

    if st.button("Run Detection"):

        start_time = time.perf_counter()

        result_image = original.copy()
        detections = []

        if algorithm == "YOLO":

            model = load_yolo()

            results = model.predict(
                source=original,
                conf=confidence,
                verbose=False
            )

            result_image = results[0].plot()
            result_image = cv2.cvtColor(
                result_image,
                cv2.COLOR_BGR2RGB
            )

            for box in results[0].boxes:
                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                class_id = int(box.cls[0])
                label = model.names[class_id]
                score = float(box.conf[0])

                detections.append({
                    "Label": label,
                    "Confidence": round(score, 3),
                    "X": x1,
                    "Y": y1,
                    "Width": x2 - x1,
                    "Height": y2 - y1
                })

        elif algorithm == "Haar Cascade":

            cascade = load_haar()

            gray = cv2.cvtColor(
                original,
                cv2.COLOR_RGB2GRAY
            )

            faces = cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5
            )

            for (x, y, w, h) in faces:

                cv2.rectangle(
                    result_image,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    3
                )

                cv2.putText(
                    result_image,
                    "Face",
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                detections.append({
                    "Label": "Face",
                    "Confidence": None,
                    "X": int(x),
                    "Y": int(y),
                    "Width": int(w),
                    "Height": int(h)
                })

        elif algorithm == "HOG + SVM":

            hog = load_hog()

            image_bgr = cv2.cvtColor(
                original,
                cv2.COLOR_RGB2BGR
            )

            boxes, weights = hog.detectMultiScale(
                image_bgr,
                winStride=(8, 8),
                padding=(8, 8),
                scale=1.05
            )

            for (x, y, w, h) in boxes:

                cv2.rectangle(
                    result_image,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    3
                )

                cv2.putText(
                    result_image,
                    "Person",
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                detections.append({
                    "Label": "Person",
                    "Confidence": None,
                    "X": int(x),
                    "Y": int(y),
                    "Width": int(w),
                    "Height": int(h)
                })

        processing_time = time.perf_counter() - start_time

        st.success("Detection completed!")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(original, use_container_width=True)

        with col2:
            st.subheader("Detected Image")
            st.image(result_image, use_container_width=True)

        st.subheader("Detection Results")

        st.metric(
            "Number of Detected Objects",
            len(detections)
        )

        st.metric(
            "Processing Time",
            f"{processing_time:.3f} seconds"
        )

        if detections:
            df = pd.DataFrame(detections)
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No objects detected.")

        output = BytesIO()
        Image.fromarray(result_image).save(output, format="PNG")

        st.download_button(
            label="Download Annotated Image",
            data=output.getvalue(),
            file_name="detected_image.png",
            mime="image/png"
        )
