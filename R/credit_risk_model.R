# Independent uncalibrated numeric logistic baseline on the Python time split.
# Base R only. Run: Rscript R/credit_risk_model.R reports/v2
# Different feature set/calibration intentionally: not exact reproduction of the Python champion.
args <- commandArgs(trailingOnly=TRUE)
dir <- if(length(args)) args[[1]] else "reports/v2"
train <- read.csv(file.path(dir,"r_train_PRIVATE.csv"))
test <- read.csv(file.path(dir,"r_test_PRIVATE.csv"))
features <- c("facility_amount","annual_income","debt_to_income","credit_score","employment_length")
for (col in features) {
  med <- median(train[[col]], na.rm=TRUE)
  if (!is.finite(med)) stop(paste("Missing entire training feature",col))
  train[[col]][is.na(train[[col]])] <- med
  test[[col]][is.na(test[[col]])] <- med
}
model <- glm(reformulate(features,"default_flag"), data=train, family=binomial())
p <- predict(model,newdata=test,type="response")
y <- test$default_flag
n1 <- sum(y==1); n0 <- sum(y==0)
if(n1==0 || n0==0) stop("Two target classes required")
auc <- (sum(rank(p,ties.method="average")[y==1])-n1*(n1+1)/2)/(n1*n0)
ord <- order(p)
end <- c(which(diff(p[ord]) != 0), length(p))
ks <- max(abs(cumsum(y[ord]==1)[end]/n1-cumsum(y[ord]==0)[end]/n0))
out <- data.frame(model="R numeric logistic baseline",AUC=auc,KS=ks,Brier=mean((p-y)^2))
write.csv(out,file.path(dir,"r_baseline_metrics.csv"),row.names=FALSE)
print(out)
