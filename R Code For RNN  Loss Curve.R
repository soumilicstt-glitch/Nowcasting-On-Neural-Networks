## RNN Regression

suppressPackageStartupMessages
({
  library(dplyr)
  library(lubridate)
  library(ggplot2)
  library(keras)
})
set.seed(50)
tensorflow::set_random_seed(50)

df=read.csv(file.choose())
df
df <- df %>% mutate(dt = ymd_hms(Timestamp, quiet = TRUE)) %>% arrange(Epoch, dt) %>% filter(!is.na(Close))
close_series <- as.numeric(df$Close)
n_obs <- length(close_series)

#Train & Test ( 80% for Train and 20% for Testing)

train_ratio <- 0.80
split_idx <- floor(n_obs * train_ratio)
train_raw <- close_series[1:split_idx]
lookback <- 20L
test_raw  <- close_series[(split_idx - lookback + 1):n_obs]
min_val <- min(train_raw)
max_val <- max(train_raw)
scale_range <- ifelse(max_val - min_val == 0, 1, max_val - min_val)
scale_fn <- function(x) (x - min_val) / scale_range
inv_scale_fn <- function(x_scaled) x_scaled * scale_range + min_val
train_scaled <- scale_fn(train_raw)
test_scaled  <- scale_fn(test_raw)

# Creating Sliding Window Multidimensional Data Structure

create_sequences <- function(series, win_len) {
  num_samples <- length(series) - win_len
  x_arr <- array(0, dim = c(num_samples, win_len, 1L))
  y_vec <- numeric(num_samples)
  
  for (i in seq_len(num_samples)) {
    x_arr[i, , 1L] <- series[i:(i + win_len - 1L)]
    y_vec[i] <- series[i + win_len]
  }
  list(X = x_arr, y = y_vec)
}
train_seq <- create_sequences(train_scaled, lookback)
test_seq  <- create_sequences(test_scaled, lookback)

X_train <- train_seq$X
y_train <- train_seq$y
X_test  <- test_seq$X
y_test  <- test_seq$y

#Model

 model <- keras_model_sequential()
model$add(layer_simple_rnn(units = 32L, activation = "tanh"))
model$add(layer_dense(units = 1L, activation = "linear"))
model$build(input_shape = shape(NULL, lookback, 1L))
model %>% compile(
  optimizer = optimizer_adam(learning_rate = 0.001),
  loss = "mse",
  metrics = list("mae")
)
summary(model)

history <- model %>% fit(
  x = X_train,
  y = y_train,
  epochs = 30L,
  batch_size = 32L,
  validation_split = 0.1,
  shuffle = FALSE,
  verbose = 0
)

#Predictions and Inverse Scaling

pred_train_scaled <- as.numeric(predict(model, X_train, verbose = 0))
pred_test_scaled  <- as.numeric(predict(model, X_test, verbose = 0))


y_train_actual <- inv_scale_fn(y_train)
y_train_pred   <- inv_scale_fn(pred_train_scaled)

y_test_actual  <- inv_scale_fn(y_test)
y_test_pred    <- inv_scale_fn(pred_test_scaled) 

#Evaluation Metrics

calc_metrics <- function(actual, pred) {
  err <- actual - pred
  rmse <- sqrt(mean(err^2))
  mae  <- mean(abs(err))
  mape <- mean(abs(err / actual)) * 100
  ss_res <- sum(err^2)
  ss_tot <- sum((actual - mean(actual))^2)
  r2 <- ifelse(ss_tot == 0, NA_real_, 1 - (ss_res / ss_tot))
  data.frame(
    RMSE = rmse,
    MAE  = mae,
    MAPE_pct = mape,
    R2   = r2
  )
}

train_metrics <- calc_metrics(y_train_actual, y_train_pred) %>%
  mutate(Dataset = "Train") %>%
  select(Dataset, everything())

test_metrics <- calc_metrics(y_test_actual, y_test_pred) %>%
  mutate(Dataset = "Test") %>%
  select(Dataset, everything())

eval_matrix <- bind_rows(train_metrics, test_metrics)
print(eval_matrix, row.names = FALSE)


calc_metrics <- function(actual, pred) {
  err <- actual - pred
  rmse <- sqrt(mean(err^2))
  mae  <- mean(abs(err))
  mape <- mean(abs(err / actual)) * 100
  ss_res <- sum(err^2)
  ss_tot <- sum((actual - mean(actual))^2)
  r2 <- ifelse(ss_tot == 0, NA_real_, 1 - (ss_res / ss_tot))
  data.frame(
    RMSE = rmse,
    MAE  = mae,
    MAPE_pct = mape,
    R2   = r2
  )

train_metrics <- calc_metrics(y_train_actual, y_train_pred) %>%
  mutate(Dataset = "Train") %>%
  select(Dataset, everything())

test_metrics <- calc_metrics(y_test_actual, y_test_pred) %>%
  mutate(Dataset = "Test") %>%
  select(Dataset, everything())

eval_matrix <- bind_rows(train_metrics, test_metrics)
print(eval_matrix, row.names = FALSE)

#Loss Curve 

loss_df <- data.frame(
  epoch = seq_along(history$metrics$loss),
  train_loss = history$metrics$loss,
  val_loss   = history$metrics$val_loss
)
loss_plot <- ggplot(loss_df, aes(x = epoch)) +
geom_line(aes(y = train_loss, color = "Train Loss (MSE)"), linewidth = 1) +
geom_line(aes(y = val_loss, color = "Validation Loss (MSE)"), linewidth = 1) +
labs(title = "RNN Regression Loss Curve (NIFTY 50 Close)",x = "Epoch",y = "Mean Squared Error (Scaled)",color = "Curve")
+
theme_minimal()

print(loss_plot)

