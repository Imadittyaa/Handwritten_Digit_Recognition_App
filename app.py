import cv2
import numpy as np
import streamlit as st
from streamlit_drawable_canvas import st_canvas
import tensorflow as tf
import os

st.set_page_config(page_title="Digit Predictor", page_icon="✍️")
st.title("✍️ Draw a Digit & Predict")
st.info("**Note:** Clear, well-centered digits drawn inside the canvas typically achieve a **90%+ confidence score** for the correct prediction."
"If confidence drops below 90%, try redrawing the digit larger and closer to the center.")

@st.cache_resource
def load_model():
    MODEL_PATH=os.path.join(os.path.dirname(__file__),'model','digit_recognizer.keras')
    return tf.keras.models.load_model(MODEL_PATH,compile=False)

model = load_model()

col1, col2 = st.columns(2)

with col1:
    st.write("Draw a single digit (0–9):")
    canvas_result = st_canvas(
        stroke_width=18,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        return_image_data=True,
        key="digit_canvas",
    )

with col2:
    resized=np.zeros((28,28),dtype="uint8")
    preds=np.zeros(10,dtype="float32")
    has_drawing=False

    if canvas_result.image_data is not None:
        img = canvas_result.image_data.astype("uint8")
        gray = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
        if np.count_nonzero(gray>20)>15:
            has_drawing=True
            resized = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
            input_tensor = (resized / 255.0).reshape(1, 28, 28, 1)
            preds = model.predict(input_tensor, verbose=0)[0]

    if has_drawing:
        predicted_digit = int(np.argmax(preds))
        confidence = float(np.max(preds)) * 100

        if confidence >= 90.0:
            st.success(f"Predicted Digit: **{predicted_digit}** (Confidence: **{confidence:.2f}%**)")
        else:
            st.warning(
                    f"Predicted Digit: **{predicted_digit}** (Confidence: **{confidence:.2f}%**) — "
                    "Correct digit predictions typically have a 90%+ confidence score. Try centering your drawing."
            )

    else:
        st.info("Draw a digit (0-9) in the black box to see the prediction.")
    st.image(resized, caption="28x28 Model Input", width=100)
    st.bar_chart(preds)
