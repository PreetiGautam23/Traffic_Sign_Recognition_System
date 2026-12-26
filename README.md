# Traffic Sign Recognition System

A deep learning-based application for automated classification of Indian traffic signs using Convolutional Neural Networks (CNN). The system integrates image processing and deep learning techniques to recognize traffic signs through uploaded images, webcam capture, and video analysis.

**Live Demo:** [Traffic Sign Recognition System](https://trafficsignrecognitionsystem-f9ghn4nykigptzeqbdknyy.streamlit.app/)

## 1. Project Overview

The Traffic Sign Recognition System is designed to identify and classify Indian traffic signs into 10 predefined categories using a CNN-based image classification model.

The application provides an interactive interface built with Streamlit, enabling users to submit images, capture images through a webcam, or upload videos for traffic sign analysis. Predictions are displayed along with confidence scores and class-wise probability distributions.

## 2. Key Features

- **Image Classification:** Identifies traffic signs from uploaded images.
- **Webcam-Based Recognition:** Captures images through the device camera for classification.
- **Video Analysis:** Processes uploaded videos frame by frame to identify traffic signs.
- **Confidence Estimation:** Displays the confidence score associated with each prediction.
- **Probability Visualization:** Provides a class-wise probability distribution for model predictions.
- **Interactive Web Interface:** Offers an accessible interface developed using Streamlit.

## 3. Supported Traffic Sign Categories

The model classifies traffic signs into the following 10 categories:

| No. | Traffic Sign Category |
|---|---|
| 1 | Give Way |
| 2 | No Entry |
| 3 | No Horn |
| 4 | No Parking |
| 5 | Pedestrian Crossing |
| 6 | School Ahead |
| 7 | Speed Limit 50 |
| 8 | Stop |
| 9 | Turn Left |
| 10 | Traffic Signal |

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow / Keras | Deep learning model development and inference |
| CNN | Traffic sign image classification |
| OpenCV | Image processing and video frame handling |
| NumPy | Numerical operations and array processing |
| Pillow (PIL) | Image loading and manipulation |
| Streamlit | Interactive web application |
| Google Colab | Model development and experimentation |

## 5. Project Structure

```text
Traffic_Sign_Recognition_System/
│
├── Traffic_Sign_Recognition.ipynb
├── app.py
├── requirements.txt
└── README.md
```

**Trained Model:** The trained model, `traffic_sign_model.h5`, is hosted separately under [GitHub Releases](https://github.com/PreetiGautam23/Traffic_Sign_Recognition_System/releases/tag/v1.0). The application automatically downloads the model when it is not available locally.

## 6. Installation and Execution

### Prerequisites

- Python 3.9 or later
- pip package manager

### Step 1: Clone the Repository

```bash
git clone https://github.com/PreetiGautam23/Traffic_Sign_Recognition_System.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Traffic_Sign_Recognition_System
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

The application will launch in your default web browser.

## 7. Deployment

The application is deployed using Streamlit Community Cloud.

**Live Application:** [Open Traffic Sign Recognition System](https://trafficsignrecognitionsystem-f9ghn4nykigptzeqbdknyy.streamlit.app/)

## 8. Source Code and Model

- **GitHub Repository:** [Traffic Sign Recognition System](https://github.com/PreetiGautam23/Traffic_Sign_Recognition_System)
- **Trained Model:** [Download from GitHub Releases](https://github.com/PreetiGautam23/Traffic_Sign_Recognition_System/releases/tag/v1.0)

---

*This project demonstrates the application of deep learning and computer vision techniques to traffic sign classification through an interactive web-based system.*
