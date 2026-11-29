# Nowcasting-On-Neural-Networks
NIFTY 50 nowcasting in R comparing MLP (nnet), Simple RNN, and LSTM on NIFTY50.csv. Models capture non-linear and sequential market dynamics via train-only scaling, lookback windows, chronological splits, RMSE/MAE/MAPE/R2, and loss curves. LSTM outperforms RNN and MLP on multi-step temporal patterns.
# Nowcasting On Neural Networks (NIFTY 50)

## Overview
This repository presents a comparative neural network study for nowcasting **NIFTY 50** index movements in **R** using `NIFTY50.csv`. It evaluates three architectures—a static **Multilayer Perceptron (MLP)** implemented via `nnet`, a **Simple Recurrent Neural Network (RNN)**, and a **Long Short-Term Memory (LSTM)** network—to examine how non-linear feature mapping and sequential memory handle financial time series data.

## Models Evaluated and Rationale
* **Multilayer Perceptron (MLP — `nnet`):** Applied to capture non-linear relationships across lagged market features (`Open`, `High`, `Low`, `Close`, and `Volume`) within a single-hidden-layer feed-forward structure. While effective at non-linear mapping, a standard MLP treats each input row independently rather than modeling ordered sequences across multiple lags.
* **Simple RNN:** Introduced to process ordered sequences of `Close` prices across lookback windows (`shuffle = FALSE`) with recurrent hidden states (`tanh` activation) that retain short-term historical context. However, standard RNNs can suffer from vanishing or exploding gradients over longer sequences.
* **LSTM:** Incorporated with gated memory cells (forget, input, and output gates) to preserve relevant temporal dependencies across multi-step lookback windows more reliably than a vanilla RNN, making it better suited to noisy financial series.

## Methodology and Workflow
1. **Data Preparation & Chronological Split:** Clean `NIFTY50_cleaned_final_csv.csv`, handle missing values without leaking future observations, and split the data chronologically into training and testing sets.
2. **Feature Scaling & Windowing:** Apply Min-Max scaling strictly using training-set parameters to prevent data leakage, then construct lagged predictors or rolling lookback sequences (`shuffle = FALSE` to preserve time order).
3. **Model Training & Loss Tracking:** Train the MLP via `nnet` across iteration limits (`maxit`) and train the RNN/LSTM models with Adam optimization, MSE loss, validation monitoring, and `ggplot2` training versus validation loss curves.
4. **Performance Evaluation:** Compare predictions on training and test sets using **MSE**, **RMSE**, **MAE**, **MAPE**, and **R²**.

## Performance Summary
Across the three architectures, **LSTM** achieves stronger overall performance for multi-step sequential nowcasting than the **Simple RNN** and the static **MLP** because its gating mechanism retains useful temporal patterns across lookback windows while mitigating gradient decay. The **Simple RNN** improves upon static lag modeling for short sequences, whereas the **MLP** serves as a strong non-linear baseline for single-step lagged features.

## Author
Soumili Chakraborty

## Mentor
* **Mentor:** Koustab Ghosh
*
