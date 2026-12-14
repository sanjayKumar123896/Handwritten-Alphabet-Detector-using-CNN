# Handwritten Alphabet Detector Using CNN

## 1. Project Overview

The Handwritten Alphabet Detector is a deep learning-based application that recognizes handwritten English alphabets (A–Z) using a Convolutional Neural Network (CNN).

Users can draw an alphabet on a graphical interface, and the application predicts the corresponding letter along with its confidence score and Top 3 predictions.

## 2. Objectives

- To recognize handwritten English alphabets from A to Z.
- To develop a CNN model for image classification.
- To preprocess handwritten images for accurate prediction.
- To build a user-friendly graphical interface using Python Tkinter.
- To display prediction results and confidence scores.

## 3. Technologies Used

- **Programming Language:** Python
- **Deep Learning:** TensorFlow and Keras
- **Libraries:** NumPy, Matplotlib, Pillow
- **GUI:** Tkinter
- **Dataset:** EMNIST Letters
- **Development Environment:** Visual Studio Code

## 4. CNN Model Architecture

The CNN model consists of the following layers:

1. Input Layer – 28 × 28 grayscale image.
2. Conv2D – 32 filters with ReLU activation.
3. MaxPooling2D – Reduces feature map dimensions.
4. Conv2D – 64 filters with ReLU activation.
5. MaxPooling2D – Further reduces dimensions.
6. Flatten – Converts feature maps into a one-dimensional vector.
7. Dense – 128 neurons with ReLU activation.
8. Dropout – Reduces overfitting.
9. Output Layer – 26 neurons with Softmax activation.

## 5. Dataset

The project uses the EMNIST Letters dataset containing handwritten English alphabets from A to Z.

- Input image size: 28 × 28 pixels.
- Image type: Grayscale.
- Number of classes: 26.
- Output: English alphabets A–Z.

## 6. Model Training

- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Evaluation Metric: Accuracy
- Number of Epochs: 5
- Test Accuracy: Approximately 91.79%.

## 7. Image Preprocessing

The following preprocessing steps are performed:

1. Detecting the handwritten alphabet.
2. Cropping unnecessary background.
3. Resizing the image.
4. Centering the alphabet in a 28 × 28 image.
5. Converting the image into grayscale.
6. Normalizing pixel values.
7. Correcting image orientation.

## 8. Application Features

- Draw alphabets using a mouse.
- Predict handwritten letters from A to Z.
- Display predicted alphabet.
- Display prediction confidence percentage.
- Show Top 3 predictions.
- Clear the drawing canvas.
- User-friendly graphical interface.

## 9. Training and Validation Graphs

The project includes four graphs to evaluate model performance.

### 9.1 Training Accuracy

![Training Accuracy](training_accuracy.png)

### 9.2 Training Loss

![Training Loss](training_loss.png)

### 9.3 Validation Accuracy

![Validation Accuracy](validation_accuracy.png)

### 9.4 Validation Loss

![Validation Loss](validation_loss.png)

## 10. Application Screenshots

The following screenshots demonstrate the working application.

### 10.1 Main Application

![Main Application](screenshots/01_main_application.png)

### 10.2 Alphabet A Prediction

![Alphabet A](screenshots/02_letter_A.png)

### 10.3 Top 3 Predictions

![Top 3 Predictions](screenshots/03_top3_predictions.png)

### 10.4 Alphabet Z Prediction

![Alphabet Z](screenshots/04_letter_Z.png)

## 11. System Architecture

The system architecture illustrates the interaction between the user interface, image preprocessing, trained CNN model and prediction output.

![System Architecture](screenshots/System_Architecture.png)

## 12. Project Workflow

1. Start the application.
2. Load the trained CNN model.
3. User draws an alphabet.
4. Check whether the drawing canvas is empty.
5. Preprocess the handwritten image.
6. Pass the image to the CNN model.
7. Predict the alphabet.
8. Calculate confidence and Top 3 predictions.
9. Display the prediction result.

![Project Flowchart](screenshots/Project_Flowchart.png)

## 13. Project Folder Structure

```text
Handwritten_Alphabet_Detector/
│
├── dataset/
│
├── model/
│   └── alphabet_cnn.keras
│
├── screenshots/
│   ├── 01_main_application.png
│   ├── 02_letter_A.png
│   ├── 03_top3_predictions.png
│   ├── 04_letter_Z.png
│   ├── System_Architecture.png
│   └── Project_Flowchart.png
│
├── training_accuracy.png
├── training_loss.png
├── validation_accuracy.png
├── validation_loss.png
│
├── train_model.py
├── app.py
├── apps.py
├── inspect_dataset.py
├── check_orientation.py
├── requirements.txt
└── README.md
```

## 14. How to Run the Project

### Step 1: Activate Virtual Environment

```bash
venv\Scripts\activate
```

### Step 2: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 3: Run the Application

```bash
python apps.py
```

### Step 4: Test the Application

- Draw an alphabet using the mouse.
- Click the Predict button.
- View the predicted alphabet and confidence score.
- Check the Top 3 predictions.
- Click Clear to draw another alphabet.

## 15. Testing

The application was tested using all 26 English alphabets from A to Z.

The application successfully displays alphabet predictions, confidence percentages and Top 3 results.

## 16. Limitations

- Recognizes one alphabet at a time.
- Designed for uppercase English alphabets.
- Prediction accuracy depends on handwriting quality.
- Does not currently recognize complete words or sentences.

## 17. Future Enhancements

- Support lowercase alphabet recognition.
- Recognize complete words and sentences.
- Improve prediction accuracy.
- Develop a web-based application.
- Support real-time handwriting recognition.

## 18. Conclusion

The Handwritten Alphabet Detector successfully demonstrates the use of Convolutional Neural Networks for handwritten alphabet recognition.

The application combines image preprocessing, deep learning and a graphical user interface to provide handwritten alphabet predictions with confidence scores and Top 3 results.