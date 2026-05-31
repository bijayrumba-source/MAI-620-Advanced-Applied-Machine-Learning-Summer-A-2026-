# ============================================================
# MAI 620: Advanced Applied Machine Learning (Summer "A" 2026)
# Module 3 - Assignment 1
# Topic: Build a Densely Connected Neural Network in PyTorch
#        for Binary Classification
# ============================================================

import torch
import torch.nn as nn

# -------------------------------------------------------
# Step 1: Initialize Input Data and Binary Labels
# -------------------------------------------------------

X = torch.tensor([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
    [7.0, 8.0, 9.0],
    [2.0, 3.0, 4.0]
])

y = torch.tensor([
    [0.0],
    [1.0],
    [1.0],
    [0.0]
])

print("Input Data (X):")
print(X)
print("\nTarget Labels (y):")
print(y)
print("-" * 50)

# -------------------------------------------------------
# Step 2: Build the Densely Connected Neural Network
# -------------------------------------------------------
# Architecture:
#   Input layer  : 3 features
#   Hidden layer 1: 8 neurons + LeakyReLU
#   Hidden layer 2: 6 neurons + LeakyReLU
#   Hidden layer 3: 4 neurons + LeakyReLU
#   Output layer  : 1 neuron  + Sigmoid
# -------------------------------------------------------

class BinaryClassifier(nn.Module):
    def __init__(self):
        super(BinaryClassifier, self).__init__()

        # Hidden Layer 1: 3 inputs -> 8 neurons
        self.hidden1 = nn.Linear(3, 8)
        self.act1    = nn.LeakyReLU()

        # Hidden Layer 2: 8 inputs -> 6 neurons
        self.hidden2 = nn.Linear(8, 6)
        self.act2    = nn.LeakyReLU()

        # Hidden Layer 3: 6 inputs -> 4 neurons
        self.hidden3 = nn.Linear(6, 4)
        self.act3    = nn.LeakyReLU()

        # Output Layer: 4 inputs -> 1 neuron + Sigmoid
        self.output  = nn.Linear(4, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.act1(self.hidden1(x))   # Layer 1 + LeakyReLU
        x = self.act2(self.hidden2(x))   # Layer 2 + LeakyReLU
        x = self.act3(self.hidden3(x))   # Layer 3 + LeakyReLU
        x = self.sigmoid(self.output(x)) # Output  + Sigmoid
        return x

# -------------------------------------------------------
# Step 3: Instantiate the Model
# -------------------------------------------------------

model = BinaryClassifier()

print("\nModel Architecture:")
print(model)
print("-" * 50)

# -------------------------------------------------------
# Step 4: Forward Pass – Get Prediction Probabilities
# -------------------------------------------------------

# Use torch.no_grad() since we are only doing inference here
with torch.no_grad():
    predictions = model(X)

print("\nFinal Prediction Probabilities:")
for i, prob in enumerate(predictions):
    predicted_class = 1 if prob.item() >= 0.5 else 0
    print(f"  Sample {i+1}: Probability = {prob.item():.4f}  "
          f"→ Predicted Class = {predicted_class}  "
          f"(True Label = {int(y[i].item())})")

print("-" * 50)
print("\nNote: Probabilities > 0.5 → Class 1 | Probabilities ≤ 0.5 → Class 0")
print("The model weights are randomly initialized, so probabilities will")
print("vary each run. Training the model would improve these predictions.")
