install.packages("sqldf")
library(dplyr)
library(readr)
library(sqldf)

#load data
person<- read.csv(file.choose())
accident_event <- read.csv(file.choose())
atmosphere_condition <- read.csv(file.choose())
urban_rural <- read.csv(file.choose())
road_condition <- read.csv(file.choose())


type_of_accident <- sqldf("
      SELECT p.ACCIDENT_NO, p.SEX, p.AGE_GROUP, a.EVENT_TYPE_DESC
      FROM person AS p
      LEFT JOIN accident_event AS a
      ON p.ACCIDENT_NO = a.ACCIDENT_NO
      WHERE p.ROAD_USER_TYPE_DESC = 'Drivers'
      ORDER BY p.AGE_GROUP")

# It is interesting how there are up to 17 age groups where 0–4-year-olds are recorded as driving vehicles and being involved in accidents

sqldf("
      SELECT AGE_GROUP, COUNT(*) AS age_group_count
      FROM person
      WHERE ROAD_USER_TYPE_DESC = 'Drivers'
      GROUP BY AGE_GROUP
      ORDER BY age_group_count DESC")

# according to the result, the age group that are likely to involve in the accident as a drivers are 30-39. Now we only interest in this group age.
# Question: how many of them are male, and female? 

sqldf("
      SELECT AGE_GROUP, SEX, COUNT(SEX) AS sex_count
      FROM person
      WHERE ROAD_USER_TYPE_DESC = 'Drivers' AND AGE_GROUP = '30-39' AND SEX IN ('F', 'M')
      GROUP BY SEX")

# So now we are interested in male drivers who are 30-39. Now we want to find out, what type of accident they tend to involve in. 

sqldf("
      SELECT EVENT_TYPE_DESC, COUNT(*) AS accident_type_count
      FROM type_of_accident
      WHERE SEX = 'M' AND AGE_GROUP = '30-39'
      GROUP BY EVENT_TYPE_DESC
      ORDER BY accident_type_count DESC")

# Most male drivers in the group age 30-29 involve in the Collision the most. We want to find out what influence Collision to happen?
#We want to find out which indicator among these highly influence collision
# ==> a profile table include, helmet_belt_worn, asmotsphere condition, rural or urban area, road surface condition. 

View(type_of_accident)
colnames(urban_rural)

male_driver_3039 <- sqldf("
      SELECT HELMET_BELT_WORN, ATMOSPH_COND_DESC, DEG_URBAN_NAME, SURFACE_COND_DESC, a.EVENT_TYPE_DESC
      FROM person AS p
      LEFT JOIN accident_event AS a ON p.ACCIDENT_NO = a.ACCIDENT_NO
      LEFT JOIN atmosphere_condition AS ac ON p.ACCIDENT_NO = ac.ACCIDENT_NO
      LEFT JOIN urban_rural AS u ON p.ACCIDENT_NO = u.ACCIDENT_NO
      LEFT JOIN road_condition AS r ON p.ACCIDENT_NO = r.ACCIDENT_NO
      WHERE SEX = 'M' AND AGE_GROUP = '30-39' AND ROAD_USER_TYPE_DESC = 'Drivers' AND EVENT_TYPE_DESC NOT IN ('Other', 'Not known')
      AND HELMET_BELT_WORN NOT IN (8,9) AND ATMOSPH_COND_DESC <> 'Not known' AND SURFACE_COND_DESC <> 'Unk.'")

View(male_driver_3039)

#How can we answer which features might influence the likelihood of the collision -> EDA
#Since our independent variables are all categorical variables, we will use Chi-square test. 

male_driver_3039$collision_likelihood <- ifelse(male_driver_3039$EVENT_TYPE_DESC == "Collision", 1, 0)

#1 = Collision, 0 = Non-collision (Other type of accident)
#NUll hypothesis (H0)L: The two variables are independent (no relationship)
#Alternative hypothesis (H1): The two variables are not independent (There is a relationship)
#If p-value <0.05, reject the null hypothesis. 

chisq.test(table(male_driver_3039$collision_likelihood, male_driver_3039$ATMOSPH_COND_DESC))
chisq.test(table(male_driver_3039$collision_likelihood, male_driver_3039$DEG_URBAN_NAME))
chisq.test(table(male_driver_3039$collision_likelihood, male_driver_3039$SURFACE_COND_DESC))
chisq.test(table(male_driver_3039$collision_likelihood, male_driver_3039$HELMET_BELT_WORN))

#All four variables show a statistically significant association with collision likelihood. Therefore, we will treat all of them as important
#indicators to predict the likelihood of collision. The objective is to estimate the probability of collision while considering the combined 
#influence of these environmental and behavioral factors
View(male_driver_3039)
# 1 Set your desired output file path
# (replace with your own folder path if needed)
output_path <- "male_driver_3039.csv"

# 2 Write the dataset to a CSV file
write.csv(male_driver_3039, output_path, row.names = FALSE)

# 3 Check if file is created
file.exists(output_path)

## =======================
##  MACHINE LEARNING PIPELINE
## 0) Libraries
## =======================
#install.packages(c("dplyr","caret","pROC","randomForest","smotefamily","xgboost"))
library(dplyr) #Data cleaning & transformation
library(caret) # Model training & evaluation
library(pROC) #Performance metrics (ROC/AUC)
library(randomForest) #Classification via ensemble trees
library(smotefamily)#Oversampling imbalanced data
library(xgboost) #Gradient boosting model

## =======================
## 1) Preconditions
#This block ensures that:The dataset exists and the target variable collision_likelihood is present.
## =======================
stopifnot(exists("male_driver_3039")) 
if (!"collision_likelihood" %in% names(male_driver_3039)) {
  stop("Column 'collision_likelihood' not found. Create it before running this script.")
} 
## =======================
## 2) Data prep
## =======================
male_driver_3039 <- male_driver_3039[complete.cases(male_driver_3039[
  , c("HELMET_BELT_WORN","ATMOSPH_COND_DESC","DEG_URBAN_NAME","SURFACE_COND_DESC")
]), ] #Keeps only the rows that have no missing values in the key predictor columns.

#Converts categorical columns into dummy variables (0/1 columns) using model.matrix().
X <- model.matrix(
  collision_likelihood ~ HELMET_BELT_WORN + ATMOSPH_COND_DESC +
    DEG_URBAN_NAME + SURFACE_COND_DESC,
  data = male_driver_3039
)
encoded_df <- as.data.frame(X)
encoded_df <- encoded_df[, setdiff(names(encoded_df), "(Intercept)")]
encoded_df$collision_likelihood <- as.numeric(male_driver_3039$collision_likelihood)

#Splits the dataset for model training and evaluation, using a fixed seed for reproducibility.
set.seed(123)
idx <- sample(1:nrow(encoded_df), 0.7 * nrow(encoded_df))
train <- encoded_df[idx, ]
test  <- encoded_df[-idx, ]

# check class balance
table(train$collision_likelihood)
prop.table(table(train$collision_likelihood))

#Prepares target and feature variables for both numeric and categorical models.
x_train <- subset(train, select = -collision_likelihood)
y_train_num <- train$collision_likelihood
y_train_fac <- factor(train$collision_likelihood, levels = c(0,1))
x_test <- test[, colnames(x_train), drop = FALSE]
y_test_num <- test$collision_likelihood

## =======================
## 3) Helper functions
## =======================
# compare multiple models,deal with imbalanced data,tune thresholds, and compute all metrics consistently,
safe_auc <- function(y_true, y_score) {
  r <- try(roc(y_true, y_score, quiet = TRUE), silent = TRUE)
  if (inherits(r, "try-error")) return(NA_real_)
  as.numeric(auc(r))
}

metrics_bin <- function(y_true_num, y_prob, thr = 0.5) {
  y_pred <- ifelse(y_prob >= thr, 1, 0)
  tp <- sum(y_pred==1 & y_true_num==1)
  tn <- sum(y_pred==0 & y_true_num==0)
  fp <- sum(y_pred==1 & y_true_num==0)
  fn <- sum(y_pred==0 & y_true_num==1)
  
  acc  <- (tp+tn) / (tp+tn+fp+fn)
  prec <- ifelse(tp+fp > 0, tp/(tp+fp), 0)
  rec  <- ifelse(tp+fn > 0, tp/(tp+fn), 0)
  spec <- ifelse(tn+fp > 0, tn/(tn+fp), 0)
  f1   <- ifelse(prec+rec > 0, 2*prec*rec/(prec+rec), 0)
  aucv <- safe_auc(y_true_num, y_prob)
  
  c(Accuracy=acc, Precision=prec, Recall=rec, Specificity=spec, F1=f1, AUC=aucv)
}

tune_threshold <- function(y_true_num, y_prob, grid = seq(0.2, 0.8, by = 0.02)) {
  f1s <- sapply(grid, function(t) {
    y_pred <- ifelse(y_prob >= t, 1, 0)
    tp <- sum(y_pred==1 & y_true_num==1)
    fp <- sum(y_pred==1 & y_true_num==0)
    fn <- sum(y_pred==0 & y_true_num==1)
    prec <- ifelse(tp+fp > 0, tp/(tp+fp), 0)
    rec  <- ifelse(tp+fn > 0, tp/(tp+fn), 0)
    ifelse(prec+rec > 0, 2*prec*rec/(prec+rec), 0)
  })
  grid[ which.max(f1s) ]
}

## =======================
## 4) Baseline models
## =======================
# Logistic
logit_model <- glm(collision_likelihood ~ ., data = train, family = "binomial")
log_prob    <- predict(logit_model, newdata = test, type = "response")

# Threshold tuned by max-F1 (no 'metric' arg)
t_opt <- tune_threshold(y_test_num, log_prob)
log_base_metrics <- metrics_bin(y_test_num, log_prob, thr = t_opt)
print(round(log_base_metrics, 3))

# Random Forest
rf_model <- randomForest(x = x_train, y = y_train_fac, ntree = 200, importance = TRUE)
rf_prob  <- predict(rf_model, newdata = x_test, type = "prob")[, "1"]
rf_base_metrics <- metrics_bin(y_test_num, rf_prob, thr = 0.5)
print(round(rf_base_metrics, 3))


## =======================
## 5) SMOTE using smotefamily
## =======================
# smotefamily::SMOTE expects numeric target and matrix/data.frame predictors
smote_obj <- SMOTE(X = x_train, target = y_train_num, K = 5, dup_size = 0)

# Combine balanced data into one frame
smote_train <- as.data.frame(smote_obj$data)
names(smote_train)[ncol(smote_train)] <- "collision_likelihood"
smote_train$collision_likelihood <- as.numeric(smote_train$collision_likelihood)

table(smote_train$collision_likelihood)
prop.table(table(smote_train$collision_likelihood))

x_smote <- subset(smote_train, select = -collision_likelihood)
y_smote_num <- smote_train$collision_likelihood
y_smote_fac <- factor(y_smote_num, levels = c(0,1))

# --- Logistic on SMOTE data
logit_sm <- glm(collision_likelihood ~ ., data = smote_train, family = "binomial")
log_prob_sm <- predict(logit_sm, newdata = test, type = "response")
log_sm_metrics <- metrics_bin(y_test_num, log_prob_sm, thr = t_opt)
print(round(log_sm_metrics, 3))

# --- Random Forest on SMOTE data
rf_sm <- randomForest(x = x_smote, y = y_smote_fac, ntree = 300, importance = TRUE)
rf_prob_sm <- predict(rf_sm, newdata = x_test, type = "prob")[, "1"]
rf_sm_metrics <- metrics_bin(y_test_num, rf_prob_sm, thr = 0.5)
head(data.frame(Actual = y_test_num, Predicted = rf_pred, Probability = round(rf_prob, 3)))
print(round(rf_sm_metrics, 3))

## =======================
## 6) XGBoost (Gradient Boosting)
## =======================

dtrain <- xgb.DMatrix(data = as.matrix(x_train), label = y_train_num)
dtest  <- xgb.DMatrix(data = as.matrix(x_test))
neg <- sum(y_train_num == 0); pos <- sum(y_train_num == 1)
spw <- if (pos > 0) neg / pos else 1

params <- list(
  objective = "binary:logistic",
  eval_metric = "auc",
  scale_pos_weight = spw,
  max_depth = 4,
  eta = 0.1,
  subsample = 0.8,
  colsample_bytree = 0.8
)

xgb_mod  <- xgb.train(params = params, data = dtrain, nrounds = 300, verbose = 0)
xgb_prob <- predict(xgb_mod, dtest)
xgb_metrics <- metrics_bin(y_test_num, xgb_prob, thr = 0.5)

## =======================
## 7) Model comparison
## =======================
res <- rbind(
  Logit_Base  = log_base_metrics,
  RF_Base     = rf_base_metrics,
  Logit_SMOTE = log_sm_metrics,
  RF_SMOTE    = rf_sm_metrics,
  XGBoost     = xgb_metrics
)
print(round(res, 3))



#key prediction:
# --- Variable importance (Random Forest) ---
library(randomForest)
rf_model <- randomForest(
  x = x_train,
  y = y_train_fac,
  ntree = 200,
  importance = TRUE
)
varImpPlot(rf_model, main = "Random Forest Variable Importance")


barplot(table(smote_data$data$class),
        main="SMOTE Class Distribution",
        xlab="Collision Likelihood", ylab="Count",
        col=c("skyblue","tomato"))


ggplot(male_driver_3039, aes(x=SURFACE_COND_DESC, fill=factor(collision_likelihood))) +
  geom_bar(position="dodge") +
  labs(title="Collisions by Road Surface Condition",
       x="Surface Condition", y="Count",
       fill="Collision (1=Yes, 0=No)") +
  theme_minimal()


#XGBoost Feature Importance
library(xgboost)
xgb_model <- xgboost(
  data = as.matrix(x_train),
  label = y_train_num,
  nrounds = 100,
  objective = "binary:logistic"
)
importance <- xgb.importance(model = xgb_model)
xgb.plot.importance(importance, top_n = 10, main = "XGBoost Feature Importance")









## =======================
## 8) ROC Plots
## =======================
roc_log <- roc(y_test_num, log_prob)
roc_rf  <- roc(y_test_num, rf_prob)
roc_xgb <- roc(y_test_num, xgb_prob)
plot(roc_log,  main = "ROC – Logistic vs RF vs XGBoost")
plot(roc_rf,   add = TRUE, col = "red")
plot(roc_xgb,  add = TRUE, col = "green")
legend("bottomright",
       legend = c(
         paste0("Logit AUC=", round(auc(roc_log),3)),
         paste0("RF AUC=",    round(auc(roc_rf),3)),
         paste0("XGB AUC=",   round(auc(roc_xgb),3))
       ),
       bty="n")

# Variable importance for RF baseline
varImpPlot(rf_model, main = "Variable Importance – RF (Baseline)")


# Confusion matrix
rf_pred <- predict(rf_model, newdata = x_test)
cm <- table(Predicted = rf_pred, Actual = as.factor(y_test_num))
print(cm)

# ROC curve
rf_prob <- predict(rf_model, newdata = x_test, type = "prob")[,2]
roc_rf <- roc(y_test_num, rf_prob)
plot.roc(roc_rf, col="blue", main="ROC Curve - Random Forest")
auc(roc_rf)

table(y_train_fac)
smote_data <- SMOTE(X = x_train, target = y_train_fac, K = 5)
table(smote_data$data$class)





## ==== Build a final predictions table (Logit, RF, XGB) ====

# Indices for test rows (based on your earlier split)
test_idx <- setdiff(seq_len(nrow(encoded_df)), idx)

# 1) Get probabilities you already computed
# log_prob, rf_prob, xgb_prob should already exist from your code
# If needed, (re)compute class predictions:
log_pred <- ifelse(log_prob >= t_opt, 1, 0)
rf_pred  <- ifelse(rf_prob  >= 0.5,   1, 0)
xgb_pred <- ifelse(xgb_prob >= 0.5,   1, 0)

# 2) Assemble a compact predictions table
pred_df <- data.frame(
  row_id          = test_idx,                     # map back to original rows
  Actual          = y_test_num,
  Logit_Prob      = round(log_prob, 3),
  Logit_Pred      = log_pred,
  RF_Prob         = round(rf_prob, 3),
  RF_Pred         = rf_pred,
  XGB_Prob        = round(xgb_prob, 3),
  XGB_Pred        = xgb_pred
)

# 3) Add the *human-readable* original features for those test rows
#    (these are from the pre-encoded dataset)
pretty_cols <- c("HELMET_BELT_WORN","ATMOSPH_COND_DESC",
                 "DEG_URBAN_NAME","SURFACE_COND_DESC","collision_likelihood")
pretty_test <- male_driver_3039[test_idx, pretty_cols, drop = FALSE]

# 4) Combine side-by-side (features first, then predictions)
final_results <- cbind(pretty_test, pred_df[ , setdiff(names(pred_df), "row_id")])
View(final_results)
# 5) Peek and save
head(final_results, 10)
write.csv(final_results, "final_predictions.csv", row.names = FALSE)
message("Saved: final_predictions.csv")

