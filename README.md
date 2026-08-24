# Draw and Learn Neural Network

This is a small educational neural network built by a machine learning student to explore the theory through a hands-on experiment. The network is implemented from scratch with Python and NumPy, without machine learning frameworks.

The program opens a 28x28 drawing grid where the user can draw a digit from 0 to 9. The network predicts the digit, then the user provides the correct answer. Each correction performs one backpropagation and gradient descent step, and the updated weights are saved locally.

The network has 784 input values, one hidden layer with 16 neurons, and 10 output neurons. `visualizza_pesi.py` (view_weights.py) can be used to inspect the learned weights of the hidden layer.

## Weight Evolution

The `Immagini/` folder contains snapshots of the evolution of the network's learned weights, saved approximately every 100 hand-drawn digits. So far, the network has been trained interactively on more than 1,300 drawings, and the first signs of learning and increasingly structured weight patterns can already be observed in these images.

## Run

Install the dependencies:

```bash
pip install numpy matplotlib
```

Start the interactive application:

```bash
python disegna_e_impara.py
```

## Limitations

This is a learning experiment, not a production-quality digit classifier. It trains on one example at a time, uses a very small network, and learns only from the drawings provided by one user. Its accuracy and ability to generalize are therefore limited.

The project was developed with assistance from Anthropic's Claude.
