# Microgrid Frequency Stability Forecasting using Distributed Edge PMU Sensor Streams and GNNs

Course project, Artificial Intelligence
**Student:** Eldos Kubatov (No. 35)
**Domain:** Smart Energy & Microgrid Management
**Period:** 13 October – 23 November 2026

## Overview

A power grid must keep its frequency steady (50 Hz). In a microgrid with
solar panels, wind and batteries, supply and demand change quickly, so the
frequency can swing and cause outages.

This project builds a model that **forecasts grid frequency about 3 seconds
ahead**, so a fast battery system can react in time. The grid is treated as a
graph (buses = nodes, power lines = edges), and a **Spatio-Temporal Graph
Neural Network (ST-GNN)** learns from both the network structure and the
recent measurement history.

## Research Question

Can Spatio-Temporal Graph Neural Networks capture cascading grid-fault
propagation across distributed microgrid topologies?

## Approach

1. **Simulate** the IEEE 39-bus system in Python (ANDES) with several
   disturbance types: load step, generator trip, solar drop, line outage.
2. **Create data:** PMU-like measurements (frequency, voltage, phase, power)
   for every bus, split by scenario into train / validation / test sets.
3. **Baselines:** persistence ("no change"), MLP, LSTM/GRU.
4. **Main model:** ST-GNN (graph convolution + GRU/temporal convolution)
   implemented with PyTorch and PyTorch Geometric.
5. **Evaluate:** ablation (removing graph edges), per-node error analysis,
   and a test on a disturbance type unseen during training.
6. **Edge test:** export to ONNX and measure inference time.

## Evaluation Metrics

- Frequency error (MAE / RMSE, in mHz)
- Forecast accuracy at 1, 3 and 5 seconds ahead
- Inference time per prediction (ms)

## Tools

Python, ANDES, pandapower, PyTorch, PyTorch Geometric, NetworkX, Pandas,
NumPy, scikit-learn, Matplotlib, ONNX Runtime, Google Colab

## Repository Structure

```
notebooks/   Colab notebooks (simulation, data,
