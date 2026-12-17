# Quantum-classical crossover in fault-tolerant quantum dynamics simulation

This repository accompanies [arXiv:2607.16116](https://arxiv.org/abs/2607.16116). We compare fault-tolerant quantum simulation with classical tensor network and variational Monte Carlo methods for predicting the dynamics of mixed-field Ising models.

## Key results

- **Quantum-classical crossover.** The benchmarks indicate a crossover at a few tens of spins for the models and hardware assumptions studied. The quantum approach combines coherent observable estimation with a fault-tolerant implementation of small-angle rotations.
- **Hardware estimates.** For a 100-site Ising chain, the projected runtime is about 2 hours with roughly 380,000 physical qubits at a physical error rate of 10⁻³. At 10⁻⁴, this drops to about 5 minutes and 31,000 physical qubits. For the 100-site two-dimensional benchmark, the corresponding runtime estimates are about 8.5 minutes and 54 seconds.

## Data and code

This repository provides companion material for the quantum resource estimates and the classical tensor network and neural network simulations.

## Acknowledgements

J.S.'s research was supported by Schmidt Sciences LLC.
