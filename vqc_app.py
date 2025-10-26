import streamlit as st
import pennylane as qml
from pennylane import numpy as np

# Constants
FEATURES = [0.1, 0.2, 0.3]
LAYERS = 2
N_QUBITS = len(FEATURES)

# Quantum device
dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev)
def circuit(weights, x):
    for i in range(N_QUBITS):
        qml.RX(x[i], wires=i)
    for layer in range(LAYERS):
        for i in range(N_QUBITS):
            qml.RY(weights[layer, i], wires=i)
        for i in range(N_QUBITS - 1):
            qml.CNOT(wires=[i, i+1])
    return qml.expval(qml.PauliZ(0))

def build_qnn_model():
    # Initialize weights correctly
    weights = np.array(np.random.randn(LAYERS, N_QUBITS), requires_grad=True)

    def predict(x):
        return circuit(weights, x)

    def loss(x, y):
        return (predict(x) - y) ** 2

    return weights, predict, loss

# Streamlit UI
st.title("Hybrid Quantum Neural Network Demo")

features_input = []
for i in range(N_QUBITS):
    val = st.slider(f"Feature {i+1}", 0.0, 1.0, float(FEATURES[i]))
    features_input.append(val)
features_input = np.array(features_input)

target = st.slider("Target Value", -1.0, 1.0, 0.5)

if st.button("Run QNN"):
    weights, predict, loss = build_qnn_model()

    prediction = predict(features_input)
    current_loss = loss(features_input, target)

    st.write(f"Prediction: {prediction:.4f}")
    st.write(f"Loss: {current_loss:.4f}")

    opt = qml.AdamOptimizer(stepsize=0.1)
    weights = opt.step(lambda w: (circuit(w, features_input) - target) ** 2, weights)

    st.write("Performed one optimization step.")
