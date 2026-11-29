df = read.csv(file.choose())
df
ls()
dim(df) # exact number of rows and columns in NIFTY 50
head(df) # column header and 1st 6 rows of 1min data
str(df)
names(df)
summary (df)
sapply (df, class)

# Count of missing values in each column
colSums(is.na(df))

# Total missing values in the entire dataset
sum(is.na(df))

# Count of Inf or -Inf values in each column
sapply(df, function(x) sum(is.infinite(x)))

data.frame(NA_count  = colSums(is.na(df)),NaN_count = sapply(df, function(x) sum(is.nan(x))),Inf_count = sapply(df, function(x) sum(is.infinite(x))))

# Count duplicate rows
sum(duplicated(df))

# Display duplicate rows
duplicate_rows <- df[duplicated(df),]

print(duplicate_rows)

# Percentage of duplicate rows
duplicate_percentage <-(sum(duplicated(df)) / nrow(df)) * 100
print(duplicate_percentage)

# Count of negative values (< 0) in each column
sapply(df, function(x) if (is.numeric(x)) sum(x < 0, na.rm = TRUE) else 0)

# View rows that contain any negative value in numeric columns
num_cols <- sapply(df, is.numeric)
df[rowSums(df[, num_cols, drop = FALSE] < 0, na.rm = TRUE) > 0, ]

data.frame( Unique_Values  = sapply(df, function(x) length(unique(x))),Negative_Count = sapply(df, function(x) if (is.numeric(x)) sum(x < 0, na.rm = TRUE) else 0),Zero_Count     = sapply(df, function(x) if (is.numeric(x)) sum(x == 0, na.rm = TRUE) else 0))

##Statistical Method 

num_cols <- c("Epoch", "Open", "High", "Low", "Close", "Volume")

hist_measures <- do.call(rbind, lapply(num_cols, function(col) {
  x <- df[[col]]
  n <- length(x)
  rng <- max(x) - min(x)
  
  k_sturges <- nclass.Sturges(x)                 # ceil(log2(n) + 1)
  k_fd      <- nclass.FD(x)                      # Freedman-Diaconis rule
  k_scott   <- nclass.scott(x)                   # Scott's normal reference rule
  
  h_sturges <- rng / k_sturges
  h_fd      <- 2 * IQR(x) / (n^(1/3))
  h_scott   <- 3.49 * sd(x) / (n^(1/3))
  
  data.frame(
    Variable      = col,
    Sturges_Bins  = k_sturges,
    Sturges_Width = round(h_sturges, 4),
    FD_Bins       = k_fd,
    FD_Width      = round(h_fd, 4),
    Scott_Bins    = k_scott,
    Scott_Width   = round(h_scott, 4)
  )
}))

print(hist_measures, row.names = FALSE)

# Plot histograms for all numeric columns
par(mfrow = c(2, 3))
for (col in num_cols)
{
hist(df[[col]], main = paste("Histogram of", col), xlab = col, col = "steelblue", border = "white")
}

# Outliers

detect_outliers <- function(df, cols) {
  do.call(rbind, lapply(cols, function(col) {
    x <- as.numeric(df[[col]])
    x <- x[!is.na(x)]
    n <- length(x)
    
#(1.5 * IQR mild; 3.0 * IQR extreme)
    q1  <- as.numeric(quantile(x, 0.25, type = 7))
    q3  <- as.numeric(quantile(x, 0.75, type = 7))
    iqr <- q3 - q1
    
    lb_15 <- q1 - 1.5 * iqr
    ub_15 <- q3 + 1.5 * iqr
    out_iqr_15 <- sum(x < lb_15 | x > ub_15)
    
    lb_30 <- q1 - 3.0 * iqr
    ub_30 <- q3 + 3.0 * iqr
    out_iqr_30 <- sum(x < lb_30 | x > ub_30)