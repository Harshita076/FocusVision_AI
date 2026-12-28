import datetime as dt
import threading
import time

import altair as alt
import av
import cv2
import pandas as pd
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
from ultralytics import YOLO

PHONE_CLASS = 67  # "cell phone" in the COCO dataset
STATES = ["Focused", "Using phone", "Looking away"]
PINK, PURPLE = "#ec4fb4", "#9b6cf0"

st.set_page_config(page_title="FocusVision AI", layout="wide")
st.session_state.setdefault("tasks", [])
st.session_state.setdefault("times", dict.fromkeys(STATES, 0.0))
st.session_state.setdefault("timeline", [])


@st.cache_resource
def load_models():
    yolo = YOLO("yolov8n.pt")
    face = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    return yolo, face, threading.Lock()


yolo, face_detector, model_lock = load_models()


class FocusProcessor(VideoProcessorBase):
    def __init__(self):
        self.times = dict.fromkeys(STATES, 0.0)
        self.timeline = []  # (seconds, focus score)
        self.status = "Looking away"
        self.last = None

    def detect(self, img):
        # Swap in your own detector here. Return one of STATES.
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
        total = sum(self.times.values())
        if total and (not self.timeline or total - self.timeline[-1][0] >= 5):
            self.timeline.append((total, 100 * self.times["Focused"] / total))
        cv2.putText(img, self.status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (180, 79, 236), 2)
        return av.VideoFrame.from_ndarray(img, format="bgr24")


# ---------- sidebar ----------
with st.sidebar:
    st.markdown("## FocusVision AI")
    dark = st.toggle("Dark theme")
    goal = st.number_input("Focus goal (minutes)", 1, 240, 25)

bg, card, side, text, muted = (
    ("#1b1d36", "#252848", "#202340", "#f4f2ff", "#a5a3c4") if dark
    else ("#fdf5fc", "#ffffff", "#f3e3fb", "#27213d", "#7d7794")
)

st.markdown(f"""<style>
.stApp, header[data-testid="stHeader"] {{background:{bg}; color:{text};}}
section[data-testid="stSidebar"] {{background:{side};}}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label {{color:{text};}}
.stApp input, .stApp div[data-baseweb="input"], .stApp div[data-baseweb="base-input"]
  {{background:{card}; color:{text};}}
.stApp button {{background:{card}; border:1px solid {PURPLE};}}
.card {{background:{card}; border-radius:18px; padding:18px; margin-bottom:14px;
  box-shadow:0 6px 18px rgba(155,108,240,.12);}}
.num {{font-size:1.7rem; font-weight:700;}}
.muted {{color:{muted}; font-size:.85rem;}}
.ring {{width:140px; height:140px; border-radius:50%; margin:auto;
  display:flex; align-items:center; justify-content:center;}}
.hole {{width:112px; height:112px; border-radius:50%; background:{card};
  display:flex; align-items:center; justify-content:center;
  font-size:1.6rem; font-weight:700;}}
</style>""", unsafe_allow_html=True)


def fmt(seconds):
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes:02d}:{secs:02d}"


def html(content):
    st.markdown(content, unsafe_allow_html=True)


def style(chart):
    return (chart.properties(height=220, background="transparent")
            .configure_axis(labelColor=muted, titleColor=muted, gridOpacity=0.15)
            .configure_view(strokeWidth=0))


main, right = st.columns([3, 1.2], gap="large")

with main:
    hour = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).hour
    hello = "morning" if hour < 12 else "afternoon" if hour < 17 else "evening"
    html(f'<div class="card"><div class="muted">Good {hello}, Harshita</div>'
         '<h3>Ready for a focused study session?</h3>'
         '<div class="muted">Press Start to begin live tracking.</div></div>')
    st.subheader("Live tracking")
    ctx = webrtc_streamer(
        key="focus",
        video_processor_factory=FocusProcessor,
        media_stream_constraints={"video": True, "audio": False},
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    )

with right:
    st.subheader("My tasks")
    with st.form("add", clear_on_submit=True):
        name = st.text_input("New task", placeholder="Revise Python")
        if st.form_submit_button("Add task") and name.strip():
            st.session_state.tasks.append(name.strip())
    for i, task in enumerate(st.session_state.tasks):
        st.checkbox(task, key=f"task{i}")


@st.fragment(run_every=1 if ctx.state.playing else None)
def dashboard():
    proc = ctx.video_processor
    if proc:
        st.session_state.times = dict(proc.times)
        st.session_state.timeline = list(proc.timeline)
    times = st.session_state.times
    total = sum(times.values())
    score = 100 * times["Focused"] / total if total else 0
    done = min(100 * times["Focused"] / (goal * 60), 100)

    for col, state in zip(st.columns(3), STATES):
        with col:
            html(f'<div class="card"><div class="num">{fmt(times[state])}</div>'
                 f'<div class="muted">{state}</div></div>')

    for col, value, label in zip(st.columns(2), [score, done],
                                 ["Focus score", "Goal reached"]):
        with col:
            html(f'<div class="card"><div class="ring" style="background:'
                 f'conic-gradient({PINK} 0, {PURPLE} {value}%, {side} {value}%)">'
                 f'<div class="hole">{value:.0f}%</div></div>'
                 f'<p style="text-align:center">{label}</p></div>')

    left, bars = st.columns(2)
    with left:
        st.subheader("Activity")
        data = pd.DataFrame(st.session_state.timeline, columns=["sec", "score"])
        if data.empty:
            st.caption("Your focus trend appears after you start.")
        else:
            st.altair_chart(style(alt.Chart(data).mark_area(
                interpolate="monotone", color=PURPLE, opacity=0.5,
                line={"color": PINK}).encode(
                x=alt.X("sec", title="Seconds"),
                y=alt.Y("score", title="Focus %",
                        scale=alt.Scale(domain=[0, 100])))),
                use_container_width=True, theme=None)
    with bars:
        st.subheader("Time split")
        split = pd.DataFrame({"state": STATES, "sec": [times[s] for s in STATES]})
        st.altair_chart(style(alt.Chart(split).mark_bar(
            color=PINK, cornerRadius=8).encode(
            x=alt.X("state", title=None, sort=STATES, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("sec", title="Seconds"))),
            use_container_width=True, theme=None)


with main:
    dashboard()
