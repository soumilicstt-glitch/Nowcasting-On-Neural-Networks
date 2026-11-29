## MLP Regression

data=read.csv(file.choose())
data
library(neuralnet)
library(torch)
library(ggplot2)
set.seed(50)
torch_manual_seed(50)

#Load

df <- df[order(df$Epoch), ]
rownames(df) <- NULL

#80% Train and 20% Test

n_total <- nrow(df)
split_idx <- floor(0.8 * n_total)
train_df <- df[1:split_idx, ]
test_df  <- df[(split_idx + 1):n_total, ]
features <- c("Open", "High", "Low", "Volume")
target   <- "Close"

#Min max Scaling (Training Set)

x_min <- apply(train_df[, features], 2, min)
x_max <- apply(train_df[, features], 2, max)
y_min <- min(train_df[[target]])
y_max <- max(train_df[[target]])
scale_x <- function(mat)
 {
  sweep(sweep(as.matrix(mat), 2, x_min, "-"), 2, (x_max - x_min), "/")
 }
X_train_scaled <- scale_x(train_df[, features])
X_test_scaled  <- scale_x(test_df[, features])
y_train_scaled <- matrix((train_df[[target]] - y_min) / (y_max - y_min), ncol = 1)
y_test_scaled  <- matrix((test_df[[target]] - y_min) / (y_max - y_min), ncol = 1)
X_train_t <- torch_tensor(X_train_scaled, dtype = torch_float())
y_train_t <- torch_tensor(y_train_scaled, dtype = torch_float())
X_test_t  <- torch_tensor(X_test_scaled, dtype = torch_float())

#MLP Regressor

mlp_regressor <- nn_module("MLPRegressor",initialize = function(input_dim) 
{
    self$fc1 <- nn_linear(input_dim, 64)
    self$fc2 <- nn_linear(64, 32)
    self$out <- nn_linear(32, 1)
    self$relu <- nn_relu()
  },
forward = function(x) {
    x %>%
      self$fc1() %>%
      self$relu() %>%
      self$fc2() %>%
      self$relu() %>%
      self$out()
  }
)
model <- mlp_regressor(input_dim = length(features))
optimizer <- optim_adam(model$parameters, lr = 0.001)
criterion <- nn_mse_loss()

#Model Training with Mini-Batch Gradient Descent & Loss Tracking

epochs <- 60
batch_size <- 64
n_train <- nrow(X_train_scaled)
loss_history <- numeric(epochs)
for (epoch in 1:epochs)
 {
  model$train()
  perm <- sample(n_train)
  batch_losses <- c()
for (start_idx in seq(1, n_train, by = batch_size))
 {
    end_idx <- min(start_idx + batch_size - 1, n_train)
    idx <- perm[start_idx:end_idx]
optimizer$zero_grad()
    preds <- model(X_train_t[idx, ])
    loss <- criterion(preds, y_train_t[idx, ])
    loss$backward()
    optimizer$step()
batch_losses <- c(batch_losses, loss$item())
  }
  loss_history[epoch] <- mean(batch_losses)
}

#Model Testing & Inverse Transformation

model$eval()
with_no_grad
(
{
  train_pred_scaled <- as.numeric(model(X_train_t))
  test_pred_scaled  <- as.numeric(model(X_test_t))
}
)
train_pred <- train_pred_scaled * (y_max - y_min) + y_min
test_pred  <- test_pred_scaled * (y_max - y_min) + y_min
y_train_actual <- train_df[[target]]
y_test_actual  <- test_df[[target]]

# Train and Test Evaluation and Evaluation Matrix

compute_metrics <- function(actual, predicted) {
  mse  <- mean((actual - predicted)^2)
  rmse <- sqrt(mse)
  mae  <- mean(abs(actual - predicted))
  mape <- mean(abs((actual - predicted) / actual)) * 100
  r2   <- 1 - (sum((actual - predicted)^2) / sum((actual - mean(actual))^2))
  return(c(MSE = mse, RMSE = rmse, MAE = mae, MAPE = mape, R2 = r2))
}
train_metrics <- compute_metrics(y_train_actual, train_pred)
test_metrics  <- compute_metrics(y_test_actual, test_pred)

evaluation_matrix <- rbind(
  Train = round(train_metrics, 4),
  Test  = round(test_metrics, 4)
)

print("=== MLP REGRESSION EVALUATION MATRIX ===")
print(evaluation_matrix)

#Ploting the Training Loss Curve

loss_df <- data.frame
(
  Epoch = 1:epochs,
  MSE_Loss = loss_history
)
loss_plot <- ggplot(loss_df, aes(x = Epoch, y = MSE_Loss)) +
  geom_line(color = "#1f77b4", linewidth = 1) +
  geom_point(color = "#1f77b4", size = 1.5) +
  labs(
    title = "MLP Regressor Training Loss Curve (Normalized MSE)",
    x = "Epoch",
    y = "Mean Squared Error (Normalized)"
  ) +
  theme_minimal()

print(loss_plot)

