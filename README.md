
# Air Drawing Studio ✋🎨

Air Drawing Studio is a real-time computer vision application that lets users draw on their live webcam screen using simple hand gestures.

Built with Python, OpenCV, and MediaPipe, this project uses hand landmark detection to recognize gestures and create an interactive drawing experience.


## 📸 Project Demo

![Air Drawing Studio Demo](screenshots/air-drawing-demo.png)


## ✨ Features

- Real-time hand detection and tracking.
- Draw in the air using your index finger.
- Change drawing colours using the peace sign gesture.
- Erase drawings using a fist gesture.
- Pause drawing using an open palm.
- Smooth hand movement tracking.
- Save drawings as PNG images.
- Record drawing sessions as MP4 videos.
- Clear the drawing screen whenever needed.

## 🛠️ Technologies Used

- Python
- OpenCV
- MediaPipe Tasks API
- NumPy

## 🤚 Hand Gestures

| Hand Gesture | Action |
|---|---|
| Index finger up | Draw |
| Peace sign ✌️ | Change colour |
| Closed fist ✊ | Erase |
| Open palm ✋ | Pause drawing |

## ⌨️ Keyboard Controls

| Key | Action |
|---|---|
| 1–4 | Select drawing colour |
| S | Save drawing as PNG |
| R | Start/Stop video recording |
| C | Clear drawing |
| Q | Quit application |

## 📁 Project Structure

```text
Air_Drawing/
│
├── models/
│   └── hand_landmarker.task
│
├── hand_detection.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Air_Drawing
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Download the MediaPipe hand model

Create a folder named `models` and download the official Hand Landmarker model:

https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

Save the file inside the models folder as:

`models/hand_landmarker.task`

### 7. Run the application

```bash
python hand_detection.py
```

Make sure your webcam is connected and accessible.

## 🎯 What I Learned

- Computer vision fundamentals.
- Real-time hand tracking.
- Hand landmark detection.
- Gesture recognition.
- Image processing using OpenCV.
- Working with MediaPipe Tasks API.
- Building an interactive Python application.

## 👩‍💻 Author

Developed as a hands-on Python and Computer Vision learning project.
