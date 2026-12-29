# Image Segmentation with U-Net for Self-Driving Cars

This project uses TensorFlow to train a U-Net convolutional neural network capable of performing real-time image segmentation on road footage to detect vehicles, pedestrians, road lanes, and sidewalks. The model was trained using Keras with NVIDIA Tesla P100 GPU acceleration to 98.1% training accuracy and 97.7% validation accuracy.

The training data is taken from the following Kaggle repository:
https://www.kaggle.com/datasets/kumaresanmanickavelu/lyft-udacity-challenge/data.

A training example is shown below.
<p align="center"><img width="915" height="335" alt="image" src="https://github.com/user-attachments/assets/f1fae413-da73-4859-9e63-1c392bd8db8e" /></p>

The results after 30 epochs of training are shown below.

<p align="center"><img width="529" height="376" alt="image" src="https://github.com/user-attachments/assets/a8196953-e973-4ebc-ba15-5f43ddcdff1c" /></p>
