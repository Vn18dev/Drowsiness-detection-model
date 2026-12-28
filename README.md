

# Driver Drowsiness Detection System 😴

An AI-powered Driver Drowsiness Detection System designed to monitor a person's eye state and identify signs of drowsiness using deep learning and computer vision. The system analyzes facial and eye features to distinguish between **awake** and **sleeping** states, helping identify potential driver fatigue and reduce the risk of accidents caused by drowsiness.

---

## 📌 Project Overview

The **Driver Drowsiness Detection System** uses a machine learning and computer vision approach to identify whether a person is awake or experiencing drowsiness.

The system processes images and video frames using a trained deep learning model to classify eye conditions into two categories:

- **Awake:** Eyes are open and the person appears alert.
- **Sleeping:** Eyes are closed, indicating a possible sign of drowsiness.

The application provides an interactive Graphical User Interface (GUI) that supports image and video input. It analyzes the input, displays the prediction results, and generates visual alerts when sleeping or closed-eye conditions are detected.

The primary objective is to develop an intelligent monitoring system that can assist in identifying driver fatigue through automated visual analysis.

### 🎯 Project Objectives

- Develop and train a custom machine learning model for drowsiness detection.
- Identify awake and sleeping conditions using eye-state classification.
- Analyze images and video frames to detect signs of drowsiness.
- Implement real-time or frame-by-frame video monitoring.
- Generate alerts when prolonged eye closure or sleeping conditions are detected.
- Develop an interactive GUI supporting image and video processing.
- Display processed images and videos with prediction results.
- Evaluate model performance using standard classification metrics.

---

## ✨ Key Features

### 1. Eye-State Detection

- Identify whether the eyes are open or closed.
- Classify eye conditions into awake and sleeping categories.
- Display prediction labels and confidence scores.
- Detect eye-state changes across video frames.

### 2. Drowsiness Classification

The model classifies input images into two categories:

| Class | Description | Prediction Label |
|---|---|---|
| Awake | Eyes open / Person appears alert | 🟢 Awake |
| Sleeping | Eyes closed / Possible drowsiness | 🔴 Sleeping |

### 3. Drowsiness Alert System

- Identify sleeping or closed-eye conditions.
- Display visual alerts when drowsiness is detected.
- Monitor eye conditions across consecutive video frames.
- Generate warning notifications when prolonged eye closure is identified.

### 4. Image Detection

- Upload images in JPG, JPEG, and PNG formats.
- Analyze eye conditions using the trained model.
- Display prediction results.
- Show classification confidence scores.
- Preview the processed image after detection.

### 5. Video Detection

- Upload videos in MP4, AVI, and MOV formats.
- Perform frame-by-frame drowsiness detection.
- Display annotated video previews.
- Monitor eye-state predictions across frames.
- Generate downloadable processed videos.
- Display drowsiness statistics during video processing.

### 6. Interactive GUI Dashboard

- Simple and user-friendly interface.
- Separate image and video detection sections.
- Prediction statistics dashboard.
- Processed image and video preview.
- Drowsiness warning notifications.

---

## 🛠️ Technology Stack

| Technology | Application |
|---|---|
| Python | Core Programming Language |
| TensorFlow / Keras or PyTorch | Deep Learning Framework |
| OpenCV | Image and Video Processing |
| Streamlit | Graphical User Interface |
| NumPy | Numerical Operations |
| Pandas | Data Handling |
| Matplotlib | Data Visualization |
| Scikit-learn | Model Evaluation |
| Pillow | Image Processing |
| Git & GitHub | Version Control |

---

## 🏗️ System Architecture

The application follows a modular architecture consisting of five primary stages:

```text
                 INPUT MEDIA
                      |
             +--------+--------+
             |                 |
           IMAGE             VIDEO
             |                 |
             +--------+--------+
                      |
              IMAGE / FRAME
                PROCESSING
                      |
              EYE-STATE MODEL
                      |
              CLASSIFICATION
                      |
             +--------+--------+
             |                 |
           AWAKE             SLEEPING
             |                 |
          GREEN LABEL       RED LABEL
             |                 |
             +--------+--------+
                      |
              DROWSINESS CHECK
                      |
              ALERT GENERATION
                      |
               RESULT DISPLAY
                      |
                  GUI PREVIEW
```

---

## 📂 Project Directory Structure

```text
Drowsiness-Detection-System/
│
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── config/
│   ├── config.yaml
│   └── class_names.yaml
│
├── datasets/
│   └── drowsiness/
│       ├── train/
│       │   ├── awake/
│       │   └── sleeping/
│       │
│       ├── val/
│       │   ├── awake/
│       │   └── sleeping/
│       │
│       └── test/
│           ├── awake/
│           └── sleeping/
│
├── models/
│   ├── pretrained/
│   ├── trained/
│   │   └── best_model.keras
│   └── checkpoints/
│
├── training/
│   ├── train.py
│   ├── validate.py
│   ├── evaluate.py
│   └── data_preprocessing.py
│
├── detection/
│   ├── detector.py
│   ├── image_detection.py
│   ├── video_detection.py
│   ├── eye_state_classifier.py
│   └── drowsiness_monitor.py
│
├── gui/
│   ├── app.py
│   ├── image_ui.py
│   ├── video_ui.py
│   ├── components.py
│   └── styles.py
│
├── utils/
│   ├── image_utils.py
│   ├── video_utils.py
│   ├── notifications.py
│   └── visualization.py
│
├── outputs/
│   ├── images/
│   ├── videos/
│   └── reports/
│
├── tests/
│   ├── test_detection.py
│   ├── test_classifier.py
│   └── test_video.py
│
└── assets/
    ├── icons/
    ├── screenshots/
    └── logo.png
```

---

## ⚙️ Installation and Setup

### Prerequisites

Ensure that the following software is installed:

- Python 3.10 or later
- pip package manager
- Git
- VS Code or any Python-compatible IDE

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Drowsiness-Detection-System.git

cd Drowsiness-Detection-System
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare the Dataset

Organize the dataset into the following directory structure:

```text
datasets/
└── drowsiness/
    ├── train/
    │   ├── awake/
    │   └── sleeping/
    │
    ├── val/
    │   ├── awake/
    │   └── sleeping/
    │
    └── test/
        ├── awake/
        └── sleeping/
```

Each category should contain appropriately labeled images.

### Step 5: Configure the Model

Configure model parameters and class labels using the YAML files inside the `config/` directory.

Example class configuration:

```yaml
classes:
  0: awake
  1: sleeping

image_size: 224
```

Ensure that the trained model weights are available at:

```text
models/trained/best_model.keras
```

### Step 6: Run the Application

```bash
streamlit run streamlit_app.py
```

The application will launch in your default browser.

### Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. Create an app in [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select the repository and branch, and set the main file path to
   `streamlit_app.py`.
4. Choose Python 3.11.

Python dependencies are installed from `requirements.txt`; Linux runtime
libraries for OpenCV are installed from `packages.txt`. The trained person,
drowsiness, and age model weights are required and are allowed by `.gitignore`;
add them to Git so Cloud can load the same models as your local app.

---

## 🧠 Model Training

The system uses a deep learning-based image classification approach to identify eye conditions.

The model is trained using a labeled dataset containing images of open and closed eyes.

### Training Workflow

1. Collect images representing awake and sleeping eye conditions.
2. Organize the images into their respective class directories.
3. Divide the dataset into training, validation, and testing sets.
4. Perform image preprocessing and resizing.
5. Normalize image pixel values.
6. Train the classification model.
7. Validate the model using unseen validation images.
8. Evaluate model performance using the test dataset.
9. Save the trained model in the `models/trained/` directory.

### Dataset Configuration

| Dataset | Purpose |
|---|---|
| Train | Used to train the model |
| Validation | Used to monitor training performance |
| Test | Used to evaluate final model performance |

### Model Training Command

Run the training script:

```bash
python training/train.py
```

The trained model should be saved at:

```text
models/trained/best_model.keras
```

---

## 📊 Detection Output

The system generates the following information after processing an image or video:

| Parameter | Description |
|---|---|
| Eye State | Awake or Sleeping |
| Prediction | Classified output |
| Confidence Score | Model prediction confidence |
| Frame Number | Current video frame |
| Drowsiness Status | Alert or Drowsiness Detected |
| Total Frames | Number of processed video frames |

### Example Output

```text
========== DROWSINESS DETECTION RESULTS ==========

Input Type           : Video

Total Frames         : 1200
Awake Frames         : 1050
Sleeping Frames     : 150

Predicted Eye State  : Sleeping

Drowsiness Status    : WARNING

ALERT: POSSIBLE DROWSINESS DETECTED!

==================================================
```

*Note: The above is an illustrative output and not an actual model evaluation result.*

---

## 📈 Model Evaluation

The model's performance can be evaluated using the following metrics:

- **Accuracy:** Measures the percentage of correctly classified images.
- **Precision:** Measures how many predicted positive classifications are correct.
- **Recall:** Measures how many actual positive cases are correctly identified.
- **F1-Score:** Represents the harmonic mean of precision and recall.
- **Confusion Matrix:** Displays correct and incorrect classifications.
- **Inference Time:** Measures the time required to classify an image or video frame.

Actual performance metrics will be added after model training and evaluation.

---

## 🔮 Future Enhancements

- Real-time drowsiness detection using a webcam.
- Integration with facial landmark detection.
- Eye Aspect Ratio (EAR)-based eye closure monitoring.
- Detection of prolonged eye closure.
- Yawning and head-pose detection.
- Audio-based warning and alarm system.
- Integration with vehicle safety systems.
- Real-time monitoring dashboard.
- Export detection reports in PDF and CSV formats.
- Deployment through a cloud-based web application.
- Mobile application integration.

---

## 🚀 Applications

- Driver fatigue monitoring systems.
- Road safety and accident prevention.
- Fleet management systems.
- Transportation safety monitoring.
- Industrial operator monitoring.
- Driver assistance systems.
- Research in computer vision and human behavior analysis.

---

## 📜 License

This project is licensed under the MIT License. See the `LICENSE` file for details.

---

## 👨‍💻 Project Information

**Project Name:** Driver Drowsiness Detection System

**Domain:** Machine Learning | Deep Learning | Computer Vision

**Model Type:** Image Classification

**Programming Language:** Python

**Deep Learning Framework:** TensorFlow / Keras or PyTorch

**Interface:** Streamlit GUI

**Repository:** [Drowsiness Detection Model](https://github.com/Vn18dev/Drowsiness-detection-model)

---

## 🙏 Acknowledgements

- [TensorFlow](https://www.tensorflow.org/) - Deep learning framework.
- [PyTorch](https://pytorch.org/) - Deep learning framework.
- [OpenCV](https://opencv.org/) - Computer vision tools.
- [Streamlit](https://streamlit.io/) - GUI development.
- [Scikit-learn](https://scikit-learn.org/) - Machine learning evaluation.

---

⭐ If you find this project useful, consider giving the repository a star!

**Building intelligent systems for safer roads and smarter driver monitoring.** 🚗

