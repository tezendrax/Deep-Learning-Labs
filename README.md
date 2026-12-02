# Deep Learning Labs

This repository contains my Deep Learning lab notebooks and experiments implemented using PyTorch, NumPy, OpenCV, and Scikit-learn.

## Lab Notebooks

| # | Notebook | Topic |
|---|----------|-------|
| 01 | [Lab_01_PyTorch_Tensors_Operations.ipynb](Lab_01_PyTorch_Tensors_Operations.ipynb) | PyTorch tensor creation, indexing, element-wise ops, and matrix multiplication |
| 02 | [Lab_02_Logistic_Regression_From_Scratch.ipynb](Lab_02_Logistic_Regression_From_Scratch.ipynb) | Binary logistic regression from scratch in NumPy (sigmoid, BCE loss, gradient descent, decision boundary) |
| 03 | [Lab_03_PyTorch_MLP_MNIST_Basics.ipynb](Lab_03_PyTorch_MLP_MNIST_Basics.ipynb) | Building and training a basic MLP on MNIST with autograd inspection |
| 04 | [Lab_04_PyTorch_MLP_MNIST_Complete.ipynb](Lab_04_PyTorch_MLP_MNIST_Complete.ipynb) | Full MNIST MLP training, loss/accuracy curves, error analysis, and model saving |
| 05 | [Lab_05_Optimization_Algorithms.ipynb](Lab_05_Optimization_Algorithms.ipynb) | Comparing SGD, SGD + Momentum, RMSprop, and Adam on the Digits dataset |
| 06 | [Lab_06_Regularization_L1_L2_Early_Stopping.ipynb](Lab_06_Regularization_L1_L2_Early_Stopping.ipynb) | L1, L2 weight decay, L1+L2, and early stopping on CIFAR-10 using an MLP |
| 07 | [Lab_07_Overfitting_Regularization_Image.ipynb](Lab_07_Overfitting_Regularization_Image.ipynb) | Handling overfitting on Fashion-MNIST using data augmentation, early stopping, and Gaussian noise |
| 08 | [Lab_08_RNN_and_LSTM_Time_Series.ipynb](Lab_08_RNN_and_LSTM_Time_Series.ipynb) | Sequence forecasting with vanilla RNN and LSTM on synthetic time-series data |
| 09 | [Lab_09_CNN_CIFAR10.ipynb](Lab_09_CNN_CIFAR10.ipynb) | Multi-block CNN with BatchNorm and Dropout for CIFAR-10 image classification |
| 10 | [Lab_10_Transfer_Learning_AlexNet_VGG16.ipynb](Lab_10_Transfer_Learning_AlexNet_VGG16.ipynb) | Two-stage fine-tuning of pretrained AlexNet and VGG-16 on a 4-class pet dataset |
| 11 | [Lab_11_Object_Detection_Face_Detection.ipynb](Lab_11_Object_Detection_Face_Detection.ipynb) | Object detection with Faster R-CNN and face detection using OpenCV DNN |
| 12 | [Lab_12_RNN_LSTM_Next_Word_Prediction.ipynb](Lab_12_RNN_LSTM_Next_Word_Prediction.ipynb) | Next-word prediction and text generation using RNN and LSTM language models |
| 13 | [Lab_13_Word_Embeddings_Word2Vec_GloVe_tSNE.ipynb](Lab_13_Word_Embeddings_Word2Vec_GloVe_tSNE.ipynb) | Word2Vec (Skip-gram & CBOW), GloVe co-occurrence embeddings, and t-SNE / PCA visualizations |

## Lab PDFs

- **Combined Lab File:** [DL_Labs_Combined.pdf](DL_Labs_Combined.pdf) (all 13 labs with outputs and plots)
- **Individual PDFs:** Available in the [`PDFs/`](PDFs/) directory

## Earlier Notebooks

The repository also keeps my earlier Colab notebooks:
- `DL_Lab_1.ipynb`
- `DL_Lab_2.ipynb`
- `DL_Lab_3_Logistic_Regression.ipynb`
- `DL_Lab_4.ipynb`
- `Lab_6_Regularization_L1_L2_Early_Stopping_PyTorch_CIFAR10.ipynb`

## Setup & Usage

1. Clone the repository:
   ```bash
   git clone https://github.com/tezendrax/Deep-Learning-Labs.git
   cd Deep-Learning-Labs
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   # Linux/macOS: source venv/bin/activate
   # Windows: .\venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Open the notebooks in Jupyter or VS Code:
   ```bash
   jupyter notebook
   ```

## Author

Tejendra Singh ([@tezendrax](https://github.com/tezendrax))
