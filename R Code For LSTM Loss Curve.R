## LSTM Regression

library(keras3)
library(ggplot2)

set.seed(50)
tensorflow::set_random_seed(50)

data=read.csv(file.choose())
data

n_obs <- 400
t_idx <- seq_len(n_obs)
series_raw <- 50 + 0.05 * t_idx + 10 * sin(2 * pi * t_idx / 24) + rnorm(n_obs, mean = 0, sd = 1.5)

split_idx <- floor(0.8 * length(series_raw))
train_raw <- series_raw[seq_len(split_idx)]
test_raw  <- series_raw[(split_idx + 1):length(series_raw)]

min_val <- min(train_raw)
max_val <- max(train_raw)

scale_minmax <- function(x, min_v, max_v) {
  (x - min_v) / (max_v - min_v)
}

inv_scale_minmax <- function(x_scaled, min_v, max_v) {
  x_scaled * (max_v - min_v) + min_v
}

train_scaled <- scale_minmax(train_raw, min_val, max_val)
lookback <- 12
test_context_scaled <- scale_minmax(
  c(tail(train_raw, lookback), test_raw),
  min_val,
  max_val
)

create_sequences <- function(vec, lookback) {
  n_samples <- length(vec) - lookback
  x_mat <- matrix(0, nrow = n_samples, ncol = lookback)
  y_vec <- numeric(n_samples)
  for (i in seq_len(n_samples)) {
    x_mat[i, ] <- vec[i:(i + lookback - 1)]
    y_vec[i] <- vec[i + lookback]
  }
  x_arr <- array(x_mat, dim = c(n_samples, lookback, 1))
  list(x = x_arr, y = matrix(y_vec, ncol = 1))
}

train_seq <- create_sequences(train_scaled, lookback)
test_seq  <- create_sequences(test_context_scaled, lookback)

x_train <- train_seq$x
y_train <- train_seq$y
x_test  <- test_seq$x
y_test  <- test_seq$y

# Model 

model <- keras_model_sequential() |>
  layer_lstm(units = 64, input_shape = c(lookback, 1), return_sequences = FALSE) |>
  layer_dropout(rate = 0.2) |>
  layer_dense(units = 32, activation = "relu") |>
  layer_dense(units = 1, activation = "linear")

model |> compile(
  loss = "mse",
  optimizer = optimizer_adam(learning_rate = 0.001),
  metrics = list("mae")
)

summary(model)

# Model Training

history <- model |> fit(
  x = x_train,
  y = y_train,
  epochs = 60,
  batch_size = 16,
  validation_split = 0.2,
  shuffle = FALSE,
  verbose = 0
)

#Predicting 

pred_train_scaled <- predict(model, x_train, verbose = 0)
pred_test_scaled  <- predict(model, x_test, verbose = 0)

train_actual <- inv_scale_minmax(as.numeric(y_train), min_val, max_val)
train_pred   <- inv_scale_minmax(as.numeric(pred_train_scaled), min_val, max_val)

test_actual  <- inv_scale_minmax(as.numeric(y_test), min_val, max_val)
test_pred    <- inv_scale_minmax(as.numeric(pred_test_scaled), min_val, max_val)

# Regression Metrics

regression_metrics <- function(actual, predicted) {
  err <- actual - predicted
  rmse <- sqrt(mean(err^2))
  mae  <- mean(abs(err))
  mape <- mean(abs(err / actual)) * 100
  ss_res <- sum(err^2)
  ss_tot <- sum((actual - mean(actual))^2)
  r2 <- 1 - (ss_res / ss_tot)
  data.frame(
    RMSE = round(rmse, 4),
    MAE  = round(mae, 4),
    MAPE_pct = round(mape, 4),
    R2   = round(r2, 4)
  )
}

train_eval <- regression_metrics(train_actual, train_pred)
test_eval  <- regression_metrics(test_actual, test_pred)

metrics_summary <- rbind(
  cbind(Dataset = "Train", train_eval),
  cbind(Dataset = "Test",  test_eval)
)
print(metrics_summary)

# Loss Curve ( Actual vs Predicted Plot) 

loss_df <- data.frame(
  epoch = seq_along(history$metrics$loss),
  train_loss = history$metrics$loss,
  val_loss = history$metrics$val_loss
)

loss_long <- rbind(
  data.frame(epoch = loss_df$epoch, type = "Train Loss (MSE)", loss = loss_df$train_loss),
  data.frame(epoch = loss_df$epoch, type = "Validation Loss (MSE)", loss = loss_df$val_loss)
)

loss_plot <- ggplot(loss_long, aes(x = epoch, y = loss, color = type)) +
  geom_line(linewidth = 1) +
  labs(
    title = "LSTM Regression Training and Validation Loss Curve",
    x = "Epoch",
    y = "Mean Squared Error (MSE)",
    color = "Curve"
  ) +
  theme_minimal()

print(loss_plot)



pred_df <- data.frame(
  step = seq_along(test_actual),
  Actual = test_actual,
  Predicted = test_pred
)

pred_plot <- ggplot(pred_df, aes(x = step)) +
  geom_line(aes(y = Actual, color = "Actual"), linewidth = 1) +
  geom_line(aes(y = Predicted, color = "Predicted"), linewidth = 1, linetype = "dashed") +
  labs(
    title = "Test Set Performance: Actual vs. LSTM Predicted",
    x = "Test Observation",
    y = "Target Value",
    color = "Series"
  ) +
  theme_minimal()

print(pred_plot)