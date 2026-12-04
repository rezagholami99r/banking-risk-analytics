# Cross-validation of the PD model in R.
# Run from the project root: Rscript R/credit_risk_model.R
#
# Purpose: reproduce the Logistic Regression pipeline in R as an independent
# sanity check on the Python results.

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(caret)
  library(pROC)
})

args <- commandArgs(trailingOnly = TRUE)
data_path <- if (length(args) >= 1) args[1] else "data/processed/credit_clean.parquet"
out_path  <- if (length(args) >= 2) args[2] else "data/processed/r_pd_metrics.csv"

# arrow package reads parquet; fall back to CSV if unavailable
if (requireNamespace("arrow", quietly = TRUE)) {
  df <- arrow::read_parquet(data_path)
} else {
  csv_path <- sub("\\.parquet$", ".csv", data_path)
  df <- read_csv(csv_path, show_col_types = FALSE)
}

df <- df %>%
  filter(!is.na(default_flag)) %>%
  mutate(default_flag = factor(default_flag, levels = c(0, 1)))

set.seed(42)
idx <- createDataPartition(df$default_flag, p = 0.75, list = FALSE)
train <- df[idx, ]
test  <- df[-idx, ]

ctrl <- trainControl(
  method = "cv", number = 3,
  classProbs = TRUE, summaryFunction = twoClassSummary,
  savePredictions = "final"
)

model <- train(
  default_flag ~ facility_amount + monthly_income + debt_to_income +
    credit_score + employment_length,
  data = train, method = "glm", family = "binomial",
  trControl = ctrl, metric = "ROC",
  preProcess = c("medianImpute", "center", "scale")
)

probs <- predict(model, newdata = test, type = "prob")[, "1"]
roc_obj <- roc(as.numeric(as.character(test$default_flag)), probs, quiet = TRUE)

metrics <- data.frame(
  model = "R_logistic_regression",
  AUC   = as.numeric(auc(roc_obj)),
  KS    = max(roc_obj$sensitivities + roc_obj$specificities) - 1
)
write_csv(metrics, out_path)
cat("R cross-check metrics:\n")
print(metrics)