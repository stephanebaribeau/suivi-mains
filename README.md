# Hand Tracking

Real-time hand detection and tracking from a webcam, built with Python, MediaPipe and OpenCV.

The program finds the 21 landmarks of each hand, draws the hand skeleton live, and records the movements so they can be analyzed later.

## Goals

- Detect one or two hands in the webcam feed
- Display the 21 landmarks and the skeleton of each hand
- Track movement (trajectory, speed)
- Recognize simple gestures (number of raised fingers, distance between hands)
- Record movements to a CSV file for analysis

## Progress

| Step | Description | Status |
|------|-------------|--------|
| 1 | Project and environment setup | Done |
| 2 | Open the webcam and display FPS | Done |
| 3 | Detect a hand and display its 21 landmarks | To do |
| 4 | Draw the hand skeleton | To do |
| 5 | Track two hands and draw the distance between them | To do |
| 6 | Movement trajectory and speed | To do |
| 7 | Record movements to CSV | To do |

## Requirements

- Windows, macOS or Linux
- Python 3.9 to 3.14 (MediaPipe does not support Python 3.15 yet)
- A webcam

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/stephanebaribeau/suivi-mains
cd suivi-mains
```

### 2. Create and activate a virtual environment

Windows (PowerShell):

```powershell
py -3.14 -m venv .venv
.venv\Scripts\activate
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.

macOS / Linux:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

MediaPipe installs its own OpenCV build (`opencv-contrib-python`). Do not install `opencv-python` on top of it: both packages provide the `cv2` module and will conflict.

### 4. Download the hand landmark model

The model (about 7.5 MB) is not tracked in Git. Download it into the `models/` folder.

Windows:

```powershell
curl.exe -L --create-dirs -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

macOS / Linux:

```bash
curl -L --create-dirs -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

### 5. Check the installation

```bash
python -c "import sys, mediapipe as mp, cv2; print(sys.executable); print('MediaPipe', mp.__version__, '| OpenCV', cv2.__version__)"
```

The printed path should point to the project's `.venv` folder.

## Usage

```bash
python main.py
```

Press `q` to quit (the video window must have focus).

## Project structure

```
suivi-mains/
├── data/                      # Recorded movements (CSV, not tracked)
├── models/
│   └── hand_landmarker.task   # MediaPipe model (downloaded, not tracked)
├── .gitignore
├── main.py                    # Main program
├── README.md
└── requirements.txt
```

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `pip install mediapipe` fails | Check `python --version`. You need Python 3.9 to 3.14. |
| `Could not enumerate video devices` | No camera found. Make sure it is plugged in and works in the Windows Camera app. |
| "Could not open the webcam" | Close other apps using the camera (Teams, Zoom, etc.) or try `CAMERA_INDEX = 1`. |
| Python cannot access the camera | Settings > Privacy & security > Camera > enable "Let desktop apps access your camera". |
| Camera is slow to open (Windows) | Use `cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)`. |
| Wrong Python interpreter | Make sure `(.venv)` shows in the terminal prompt, otherwise activate the environment again. |

## How it works

1. OpenCV reads a frame from the webcam, about 30 times per second.
2. The frame is passed to the MediaPipe Hand Landmarker model.
3. For each hand, the model returns 21 landmarks (x, y, z) and whether it is a left or right hand.
4. The program draws the landmarks and the skeleton, then compares positions from one frame to the next to track movement.

```
        8   12  16  20      <- fingertips
        |   |   |   |
        7   11  15  19
        |   |   |   |
   4    6   10  14  18
    \   |   |   |   |
     3  5---9---13--17      <- finger bases
      \  \          /
       2  \        /
        \  \      /
         1--0----            <- 0 = wrist
```

## Resources

- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- [MediaPipe setup guide for Python](https://ai.google.dev/edge/mediapipe/solutions/setup_python)
- [OpenCV documentation](https://docs.opencv.org/)