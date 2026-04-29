"""
lelamp/perception
─────────────────
Perception layer for the LeLamp robot lamp.

Public surface
--------------
camera          – AbstractCamera, RealCamera, MockCamera, create_camera
face_tracker    – FaceTracker, FaceDetection, PNP_LANDMARK_INDICES
gaze_estimator  – GazeEstimator, GazeReading, GazeState
object_detector – ObjectDetector, ObjectDetection
speech_detector – SpeechDetector
tv_detector     – TVDetector, TVState
"""

from lelamp.perception.camera import (
    AbstractCamera,
    MockCamera,
    RealCamera,
    create_camera,
)
from lelamp.perception.face_tracker import (
    FaceDetection,
    FaceTracker,
    PNP_LANDMARK_INDICES,
)
from lelamp.perception.gaze_estimator import (
    GazeEstimator,
    GazeReading,
    GazeState,
)
from lelamp.perception.object_detector import ObjectDetection, ObjectDetector
from lelamp.perception.speech_detector import SpeechDetector
from lelamp.perception.tv_detector import TVDetector, TVState

__all__ = [
    # camera
    "AbstractCamera",
    "MockCamera",
    "RealCamera",
    "create_camera",
    # face tracking
    "FaceDetection",
    "FaceTracker",
    "PNP_LANDMARK_INDICES",
    # gaze
    "GazeEstimator",
    "GazeReading",
    "GazeState",
    # objects
    "ObjectDetection",
    "ObjectDetector",
    # speech
    "SpeechDetector",
    # TV
    "TVDetector",
    "TVState",
]
