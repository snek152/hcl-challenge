"""
setup.py — LeLamp package installation.

Install in editable / development mode:

    pip install -e .

Install for production:

    pip install .

The ``lelamp`` console-script entry point calls :func:`lelamp.main.main` so
the package can be launched from the shell as simply:

    lelamp --mock --dashboard
"""

from setuptools import setup, find_packages

# Runtime dependencies (mirrors requirements.txt, minus dev/test-only entries).
_INSTALL_REQUIRES = [
    # Computer vision & perception
    "opencv-python-headless>=4.8.0",
    "mediapipe>=0.10.0",
    "ultralytics>=8.0.0",       # YOLOv8
    # Vector memory
    "chromadb>=0.4.0",
    "sentence-transformers>=2.2.0",
    # LLM
    "anthropic>=0.34.0",
    # Speech pipeline
    "webrtcvad>=2.0.10",
    "pyaudio>=0.2.13",
    "SpeechRecognition>=3.10.0",
    "pyttsx3>=2.90",
    # Audio / media
    "pygame>=2.5.0",
    # Numerics & imaging
    "numpy>=1.24.0",
    "Pillow>=10.0.0",
    # Config, types, CLI
    "pydantic>=2.0.0",
    "rich>=13.0.0",
    "python-dotenv>=1.0.0",
]

setup(
    name="lelamp",
    version="1.0.0",
    description="LeLamp robot lamp — gaze-tracking, semantic memory, and LLM conversation",
    long_description=open("README.md", encoding="utf-8").read() if __import__("os").path.exists("README.md") else "",
    long_description_content_type="text/markdown",
    author="Human Computer Lab",
    python_requires=">=3.10",
    packages=find_packages(exclude=["tests*", "docs*", "scripts*"]),
    install_requires=_INSTALL_REQUIRES,
    entry_points={
        "console_scripts": [
            "lelamp = lelamp.main:main",
        ],
    },
    include_package_data=True,
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Human Machine Interfaces",
    ],
)
