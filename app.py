import os
import threading
from pathlib import Path

import requests

import av
import cv2
import dlib
import gdown
import streamlit as st
from imutils import face_utils
from scipy.spatial import distance as dist
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
# Free Cloudflare STUN Server
RTC_CONFIGURATION = {
    "iceServers": [
        {"urls": ["stun:stun.cloudflare.com:3478"]}
    ]
}


# Keep app.py, alaram.mp3, and the landmark model in the same folder.
APP_DIR = Path(__file__).resolve().parent
PREDICTOR_PATH = APP_DIR / "shape_predictor_68_face_landmarks.dat"
ALARM_PATH = APP_DIR / "alaram.mp3"

EAR_THRESHOLD = 0.25
CONSECUTIVE_FRAMES = 10


def calculate_ear(eye):
    """Calculate Eye Aspect Ratio (EAR) for one eye."""
    a = dist.euclidean(eye[1], eye[5])
    b = dist.euclidean(eye[2], eye[4])
    c = dist.euclidean(eye[0], eye[3])
    return (a + b) / (2.0 * c) if c else 0.0


@st.cache_resource
def load_face_models():
    """Load dlib's face detector and 68-point landmark predictor."""
    if not PREDICTOR_PATH.exists():
        file_id = "1Ftih_JTHoNA3LCwQ2qTvRg9XlCta0nT7"
        downloaded = gdown.download(
            id=file_id,
            output=str(PREDICTOR_PATH),
            quiet=False,
            fuzzy=True,
        )

        if not downloaded or not PREDICTOR_PATH.exists():
            raise RuntimeError(
                "Could not download shape_predictor_68_face_landmarks.dat. "
                "Check that the Google Drive file is shared as "
                "'Anyone with the link - Viewer'."
            )

    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(PREDICTOR_PATH))
    return detector, predictor


class DrowsinessProcessor(VideoProcessorBase):
    def __init__(self):
        self.detector, self.predictor = load_face_models()
        self.left_start, self.left_end = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
        self.right_start, self.right_end = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
        self.counter = 0
        self.alarm_on = False
        self.ear_value = None
        self.lock = threading.Lock()

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        image = cv2.resize(image, (640, 480))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray, 0)

        current_ear = None
        alert = False

        if faces:
            # Use the first detected face.
            face = faces[0]
            landmarks = self.predictor(gray, face)
            points = face_utils.shape_to_np(landmarks)

            left_eye = points[self.left_start:self.left_end]
            right_eye = points[self.right_start:self.right_end]

            left_ear = calculate_ear(left_eye)
            right_ear = calculate_ear(right_eye)
            current_ear = (left_ear + right_ear) / 2.0

            cv2.drawContours(
                image, [cv2.convexHull(left_eye)], -1, (0, 255, 0), 1
            )
            cv2.drawContours(
                image, [cv2.convexHull(right_eye)], -1, (0, 255, 0), 1
            )

            if current_ear < EAR_THRESHOLD:
                self.counter += 1
            else:
                self.counter = 0

            alert = self.counter >= CONSECUTIVE_FRAMES

            cv2.putText(
                image,
                f"EAR: {current_ear:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            if alert:
                cv2.putText(
                    image,
                    "DROWSINESS ALERT!",
                    (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
        else:
            self.counter = 0
            cv2.putText(
                image,
                "No face detected",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 200, 255),
                2,
            )

        # Share the latest detection result with the Streamlit UI.
        with self.lock:
            self.ear_value = current_ear
            self.alarm_on = alert

        return av.VideoFrame.from_ndarray(image, format="bgr24")


st.set_page_config(
    page_title="Driver Drowsiness Detection",
    page_icon="🚗",
    layout="wide",
)

st.title("🚗 Driver Drowsiness Detection")
st.caption("OpenCV + Dlib 68 facial landmarks + Eye Aspect Ratio (EAR)")

with st.sidebar:
    st.header("Detection settings")
    st.write(f"EAR threshold: **{EAR_THRESHOLD}**")
    st.write(f"Closed-eye frames: **{CONSECUTIVE_FRAMES}**")
    st.info(
        "Allow camera access when your browser asks. Use good lighting "
        "and keep your face visible to the camera."
    )

if not ALARM_PATH.is_file():
    st.error(
        "Alarm file not found. Put alaram.mp3 in the same folder as app.py."
    )
    st.stop()

# Read the MP3 once, rather than opening it on every UI refresh.
ALARM_BYTES = ALARM_PATH.read_bytes()

try:
    load_face_models()
except Exception as exc:
    st.error(f"Could not load the face detector: {exc}")
    st.stop()

st.subheader("Live camera")
st.write("Press START and allow browser camera access.")

def read_app_secret(name):
    """Read a secret from Streamlit Cloud, with environment fallback."""
    try:
        value = st.secrets[name]
        if value:
            return str(value)
    except Exception:
        pass
    return os.environ.get(name)


@st.cache_data(ttl=3600, show_spinner="Connecting to the TURN service...")
def get_cloudflare_ice_servers(turn_key_id, turn_key_api_token):
    """Generate short-lived STUN/TURN credentials on the server."""
    endpoint = (
        "https://rtc.live.cloudflare.com/v1/turn/keys/"
        f"{turn_key_id}/credentials/generate-ice-servers"
    )
    response = requests.post(
        endpoint,
        headers={
            "Authorization": f"Bearer {turn_key_api_token}",
            "Content-Type": "application/json",
        },
        json={"ttl": 7200},
        timeout=20,
    )
    response.raise_for_status()
    result = response.json()
    ice_servers = result.get("iceServers")
    if not ice_servers:
        raise RuntimeError("Cloudflare did not return any ICE servers.")
    return ice_servers


turn_key_id = read_app_secret("CLOUDFLARE_TURN_KEY_ID")
turn_key_api_token = read_app_secret("CLOUDFLARE_TURN_KEY_API_TOKEN")

if not turn_key_id or not turn_key_api_token:
    st.error(
        "TURN service is not configured. In Streamlit Cloud, open "
        "App settings → Secrets and add CLOUDFLARE_TURN_KEY_ID and "
        "CLOUDFLARE_TURN_KEY_API_TOKEN. Do not put these secrets in GitHub."
    )
    st.stop()

try:
    ice_servers = get_cloudflare_ice_servers(turn_key_id, turn_key_api_token)
except Exception as exc:
    st.error(
        "Could not obtain TURN connection details from Cloudflare. "
        "Check the TURN key ID, secret, and Cloudflare service status. "
        f"Details: {exc}"
    )
    st.stop()

ctx = webrtc_streamer(
    key="drowsiness-detection",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=DrowsinessProcessor,
    media_stream_constraints={"video": True, "audio": False},
    rtc_configuration={"iceServers": ice_servers},
    async_processing=True,
)

# A fragment refreshes the status independently of the video callback.
# The audio player appears only while the processor reports an alert.
@st.fragment(run_every="500ms")
def show_live_status():
    if not ctx.state.playing or not ctx.video_processor:
        st.info("Camera is stopped. Press START to begin detection.")
        return

    processor = ctx.video_processor
    with processor.lock:
        is_alert = processor.alarm_on
        ear = processor.ear_value

    if is_alert:
        st.error("⚠️ DROWSINESS ALERT — Please stop in a safe place and rest.")
        st.audio(
            ALARM_BYTES,
            format="audio/mp3",
            autoplay=True,
            loop=True,
        )
        st.warning(
            "If the browser blocks automatic playback, click the audio "
            "player's Play button once and check that the tab is not muted."
        )
    elif ear is not None:
        st.success(f"Monitoring active — EAR: {ear:.2f}")
    else:
        st.info("Monitoring active — detecting face...")


show_live_status()

st.divider()
st.caption(
    "Educational prototype only. It can miss drowsiness or produce false alerts. "
    "Never rely on this app as the sole driver-safety system."
)
