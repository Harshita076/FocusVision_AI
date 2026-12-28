import threading
import time

import av
import cv2
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
from ultralytics import YOLO

PHONE_CLASS = 67  # "cell phone" in the COCO dataset

st.set_page_config(page_title="FocusVision AI", layout="centered")


@st.cache_resource
def load_models():
    yolo = YOLO("yolov8n.pt")  # pretrained CNN, downloads on first run
    face = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    return yolo, face, threading.Lock()


yolo, face_detector, model_lock = load_models()


class FocusProcessor(VideoProcessorBase):
    def __init__(self):
        self.times = {"Focused": 0.0, "Using phone": 0.0, "Looking away": 0.0}
        self.status = "Looking away"
        self.last = None

    def detect(self, img):
        with model_lock:
            result = yolo(img, classes=[PHONE_CLASS], conf=0.4, verbose=False)[0]
            if len(result.boxes) > 0:
                return "Using phone"
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
        return "Focused" if len(faces) > 0 else "Looking away"

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        self.status = self.detect(img)

        now = time.time()
        if self.last is not None:
            self.times[self.status] += min(now - self.last, 1.0)
        self.last = now

        color = (0, 180, 0) if self.status == "Focused" else (0, 0, 255)
        cv2.putText(img, self.status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        return av.VideoFrame.from_ndarray(img, format="bgr24")


def fmt(seconds):
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes:02d}:{secs:02d}"


def show_stats(times):
    total = sum(times.values())
    score = 100 * times["Focused"] / total if total else 0
    cols = st.columns(4)
    cols[0].metric("Focused", fmt(times["Focused"]))
    cols[1].metric("Phone", fmt(times["Using phone"]))
    cols[2].metric("Away", fmt(times["Looking away"]))
    cols[3].metric("Focus score", f"{score:.0f}%")
    st.progress(int(score))


st.title("FocusVision AI")
goal = st.number_input("Focus goal (minutes)", 1, 240, 25)

st.subheader("Live tracking")
ctx = webrtc_streamer(
    key="focus",
    video_processor_factory=FocusProcessor,
    media_stream_constraints={"video": True, "audio": False},
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
)

box = st.empty()

while ctx.state.playing:
    if ctx.video_processor:
        times = dict(ctx.video_processor.times)
        st.session_state["times"] = times
        with box.container():
            st.write(f"Status: **{ctx.video_processor.status}**")
            show_stats(times)
            done = min(times["Focused"] / (goal * 60), 1.0)
            st.progress(done, text=f"Goal: {done:.0%}")
    time.sleep(1)

if "times" in st.session_state:
    with box.container():
        st.subheader("Session summary")
        show_stats(st.session_state["times"])
        st.bar_chart(st.session_state["times"])
