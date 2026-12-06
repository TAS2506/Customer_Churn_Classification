# Customer Churn Classification Project
# =====================================
# Step 1: IMPORTING THE DATASET
# =====================================

#Installs the required packages if they are not installed
install.packages("tidyverse")
install.packages("rpart")
install.packages("rpart.plot")
install.packages("randomForest")
install.packages("neuralnet")
install.packages("caret")

# Loads the required packages
library(tidyverse)
library(rpart)
library(rpart.plot)
library(pROC)
library(randomForest)
library(neuralnet)
library(caret)

# Imports the data set
churn <- read.csv("data/Customer_Churn.csv")

# Checks the data set
dim(churn)

# Views variable names
names(churn)

# Examines the structure
str(churn)

# Views the first six observations
head(churn)

# ==========================================
# STEP 2: DATA QUALITY AND EXPLORATION
# ==========================================

# 1. Checks for missing values
colSums(is.na(churn))

# Totals the missing values
sum(is.na(churn))

# 2. Checks for duplicate observations
sum(duplicated(churn))

# 3. Examine the churn distribution
table(churn$Churn)

# Churn proportions
prop.table(table(churn$Churn))

# Churn percentages
prop.table(table(churn$Churn)) * 100

# 4. Examine unique values in each variable
lapply(churn, function(x) sort(unique(x)))

# 5. Checks summary statistics
summary(churn)

# ==========================================
# STEP 3: INVESTIGATING DUPLICATES
# ==========================================

# Number of unique complete observations
nrow(distinct(churn))

# Create a temporary dataset without exact duplicates
churn_unique <- distinct(churn)

# Compare churn distribution before and after deduplication
table(churn$Churn)
table(churn_unique$Churn)

# ==========================================
# STEP 4: INVESTIGATING CATEGORICAL VARIABLES
# ==========================================

# Relationship between Status and Churn
table(churn$Status, churn$Churn)

# Proportions within each Status category
prop.table(
  table(churn$Status, churn$Churn),
  margin = 1
)

# Relationship between Age and Age Group
table(churn$Age.Group, churn$Age)

# Examine Charge Amount values
table(churn$Charge..Amount)

# ==========================================
# STEP 5: CHECKING VARIABLE TYPES
# ==========================================

sapply(churn, class)

# Number of distinct values in each variable
sapply(churn, function(x) length(unique(x)))

# Check the values and frequencies of Charge Amount
table(churn$Charge..Amount)

# Check the values and frequencies of the categorical variables
table(churn$Complains)
table(churn$Tariff.Plan)
table(churn$Status)
table(churn$Churn)

# Check the data types
str(churn)

# Display all records where Charge Amount equals 10
churn %>%
  filter(Charge..Amount == 10)

# Keep the original dataset unchanged
churn_clean <- churn %>%
  select(-Age.Group) %>%
  mutate(
    Complains = factor(Complains),
    Tariff.Plan = factor(Tariff.Plan),
    Status = factor(Status),
    Churn = factor(Churn, levels = c(0, 1))
  )

# Check the prepared dataset
str(churn_clean)

# Check the outcome variable
table(churn_clean$Churn)

# Check the dimensions
dim(churn_clean)


set.seed(123)

train_index <- createDataPartition(
  churn_clean$Churn,
  p = 0.80,
  list = FALSE
)

train_data <- churn_clean[train_index, ]
test_data <- churn_clean[-train_index, ]

dim(train_data)
dim(test_data)

prop.table(table(train_data$Churn))
prop.table(table(test_data$Churn))

# Count duplicate rows
sum(duplicated(churn))

# Create a dataset without exact duplicates
churn_deduplicated <- churn %>%
  distinct()

# Compare dataset sizes
nrow(churn)
nrow(churn_deduplicated)

# Compare churn proportions
prop.table(table(churn$Churn))
prop.table(table(churn_deduplicated$Churn))
# Examine Status against Churn
table(churn_deduplicated$Status,
      churn_deduplicated$Churn)

# Calculate churn rate for each Status group
prop.table(
  table(churn_deduplicated$Status,
        churn_deduplicated$Churn),
  margin = 1
)

# Summary of Customer.Value
summary(churn_deduplicated$Customer.Value)

# Compare Customer.Value between churn groups
aggregate(
  Customer.Value ~ Churn,
  data = churn_deduplicated,
  FUN = mean
)

# Compare median Customer.Value between churn groups
aggregate(
  Customer.Value ~ Churn,
  data = churn_deduplicated,
  FUN = median
)

# Compare average Customer.Value by Status
aggregate(
  Customer.Value ~ Status,
  data = churn_deduplicated,
  FUN = mean
)

# Compare median Customer.Value by Status
aggregate(
  Customer.Value ~ Status,
  data = churn_deduplicated,
  FUN = median
)

# Create the modelling dataset
churn_model <- churn_deduplicated %>%
  select(-Age.Group) %>%
  mutate(
    Complains = factor(Complains),
    Tariff.Plan = factor(Tariff.Plan),
    Status = factor(Status),
    Age = factor(Age),
    Churn = factor(Churn, levels = c(0, 1))
  )

# Check the structure
str(churn_model)

# Check dataset dimensions
dim(churn_model)

# Check churn distribution
table(churn_model$Churn)

# Set seed for reproducibility
set.seed(123)

# Create stratified 80:20 split
train_index <- createDataPartition(
  churn_model$Churn,
  p = 0.80,
  list = FALSE
)

# Create training and testing datasets
train_data <- churn_model[train_index, ]
test_data <- churn_model[-train_index, ]

# Check dataset dimensions
dim(train_data)
dim(test_data)

# Check churn proportions in each dataset
prop.table(table(train_data$Churn))
prop.table(table(test_data$Churn))

# ==========================================
# 4.1 Logistic Regression (GLM)
# ==========================================

# Fit logistic regression model
logistic_model <- glm(
  Churn ~ .,
  data = train_data,
  family = binomial(link = "logit")
)

# Display model results
summary(logistic_model)

# Examine churn counts by age category
table(train_data$Age, train_data$Churn)

# Calculate churn proportions within each age category
prop.table(
  table(train_data$Age, train_data$Churn),
  margin = 1
)

# Remove Age from the training and testing datasets
train_data <- train_data %>%
  select(-Age)

test_data <- test_data %>%
  select(-Age)

logistic_model <- glm(
  Churn ~ .,
  data = train_data,
  family = binomial(link = "logit")
)

summary(logistic_model)

# Calculate odds ratios
odds_ratios <- exp(coef(logistic_model))

# Display odds ratios
round(odds_ratios, 3)

# Predict churn probabilities for the test dataset
predicted_probabilities <- predict(
  logistic_model,
  newdata = test_data,
  type = "response"
)

# Convert probabilities into predicted classes
predicted_classes <- ifelse(
  predicted_probabilities >= 0.5,
  1,
  0
)

# Convert predictions into a factor
predicted_classes <- factor(
  predicted_classes,
  levels = c(0, 1)
)

# Compare predicted and actual churn
table(
  Actual = test_data$Churn,
  Predicted = predicted_classes
)

# Store the confusion matrix
cm <- table(
  Actual = test_data$Churn,
  Predicted = predicted_classes
)

confusion_matrix <- table(
  Actual = test_data$Churn,
  Predicted = predicted_classes
)

confusion_matrix

# Extract the four values
TN <- cm["0", "0"]
TP <- cm["1", "1"]
FP <- cm["0", "1"]
FN <- cm["1", "0"]

# Calculate performance measures
accuracy <- (TP + TN) / (TP + TN + FP + FN)

sensitivity <- TP / (TP + FN)

specificity <- TN / (TN + FP)

precision <- TP / (TP + FP)

f1_score <- 2 * (precision * sensitivity) /
  (precision + sensitivity)

# Display results as percentages
data.frame(
  Measure = c(
    "Accuracy",
    "Sensitivity (Recall)",
    "Specificity",
    "Precision",
    "F1-score"
  ),
  Percentage = round(
    c(accuracy, sensitivity, specificity, precision, f1_score) * 100,
    2
  )
)

# Calculate ROC curve
roc_logistic <- roc(
  response = test_data$Churn,
  predictor = predicted_probabilities
)

# Calculate AUC
auc(roc_logistic)
# Test different probability thresholds
thresholds <- c(0.3, 0.4, 0.5, 0.6)

threshold_results <- data.frame()

for (threshold in thresholds) {
  
  predicted <- factor(
    ifelse(predicted_probabilities >= threshold, 1, 0),
    levels = c(0, 1)
  )
  
  cm <- table(
    Actual = test_data$Churn,
    Predicted = predicted
  )
  
  TN <- cm["0", "0"]
  TP <- cm["1", "1"]
  FP <- cm["0", "1"]
  FN <- cm["1", "0"]
  
  sensitivity <- TP / (TP + FN)
  specificity <- TN / (TN + FP)
  
  threshold_results <- rbind(
    threshold_results,
    data.frame(
      Threshold = threshold,
      Sensitivity = round(sensitivity * 100, 2),
      Specificity = round(specificity * 100, 2)
    )
  )
}

threshold_results
# Fit logistic regression without Customer.Value
logistic_model_clean <- glm(
  Churn ~ . - Customer.Value,
  data = train_data,
  family = binomial(link = "logit")
)

# View model summary
summary(logistic_model_clean)

# Predict probabilities on the test dataset
predicted_probabilities_clean <- predict(
  logistic_model_clean,
  newdata = test_data,
  type = "response"
)

# Calculate ROC curve
roc_logistic_clean <- roc(
  response = test_data$Churn,
  predictor = predicted_probabilities_clean
)

# Display AUC
auc(roc_logistic_clean)

# Fit logistic regression without Status or Customer.Value
logistic_model_final <- glm(
  Churn ~ . - Status,
  data = train_data %>% select(-Customer.Value),
  family = binomial(link = "logit")
)

# Predict probabilities
predicted_probabilities_final <- predict(
  logistic_model_final,
  newdata = test_data %>% select(-Customer.Value),
  type = "response"
)

# Calculate ROC curve
roc_logistic_final <- roc(
  response = test_data$Churn,
  predictor = predicted_probabilities_final
)

# Display AUC
auc(roc_logistic_final)

# ============================================================
# 4.2 Decision Tree Classification
# ============================================================

# 4.2.1 Fitting the Initial Decision Tree

set.seed(123)

tree_model <- rpart(
  Churn ~ . - Customer.Value,
  data = train_data,
  method = "class"
)

# Display the model
print(tree_model)

# Display the complexity parameter table
printcp(tree_model)

# 4.2.2 Evaluating Tree Complexity and Pruning

# Plot cross-validation results
plotcp(tree_model)

# 4.2.3 Pruning the Decision Tree

# Prune the tree using the selected complexity parameter
pruned_tree <- prune(
  tree_model,
  cp = 0.012605
)

# Display the pruned tree
print(pruned_tree)

# 4.2.3 Pruning the Decision Tree

# Prune the tree using the selected complexity parameter
pruned_tree <- prune(
  tree_model,
  cp = 0.012605
)

# Display the pruned tree
print(pruned_tree)

printcp(pruned_tree)

# 4.2.4 Visualising the Pruned Decision Tree

rpart.plot(
  pruned_tree,
  type = 2,
  extra = 104,
  fallen.leaves = TRUE,
  tweak = 1.4,
  cex = 0.8,
  faclen = 0,
  shadow.col = "grey",
  nn = TRUE,
  main = "Pruned Decision Tree for Customer Churn"
)

# 4.2.5 Decision Tree Model Evaluation
# Predict churn probabilities
tree_probabilities <- predict(
  pruned_tree,
  newdata = test_data,
  type = "prob"
)

# Convert probabilities into predicted classes
tree_predictions <- factor(
  ifelse(tree_probabilities[, "1"] >= 0.5, 1, 0),
  levels = c(0, 1)
)
tree_cm <- table(
  Actual = test_data$Churn,
  Predicted = tree_predictions
)

print(tree_cm)

# Calculate decision tree performance metrics

TN <- tree_cm[1, 1]
FP <- tree_cm[1, 2]
FN <- tree_cm[2, 1]
TP <- tree_cm[2, 2]

tree_accuracy <- (TP + TN) / sum(tree_cm)
tree_sensitivity <- TP / (TP + FN)
tree_specificity <- TN / (TN + FP)
tree_precision <- TP / (TP + FP)
tree_f1 <- 2 * (tree_precision * tree_sensitivity) /
  (tree_precision + tree_sensitivity)

# Display results
tree_accuracy
tree_sensitivity
tree_specificity
tree_precision
tree_f1

# Calculate ROC curve for decision tree

roc_tree <- roc(
  response = test_data$Churn,
  predictor = tree_probabilities[, "1"]
)

# Display AUC
auc(roc_tree)

# ============================================================
# 4.3 Random Forest Classification
# ============================================================

# 4.3.1 Fitting the Initial Random Forest Model
set.seed(123)

rf_model <- randomForest(
  Churn ~ . - Customer.Value,
  data = train_data,
  ntree = 500,
  importance = TRUE
)

# Display model results
print(rf_model)

# 4.3.2 Random Forest Variable Importance

# Calculate variable importance
importance(rf_model)

# Plot variable importance
varImpPlot(
  rf_model,
  main = "Random Forest Variable Importance"
)

# 4.3.3 Random Forest Model Evaluation

# Predict churn probabilities
rf_probabilities <- predict(
  rf_model,
  newdata = test_data,
  type = "prob"
)

# Convert probabilities into predicted classes
rf_predictions <- factor(
  ifelse(rf_probabilities[, "1"] >= 0.5, 1, 0),
  levels = c(0, 1)
)

# Create confusion matrix
rf_cm <- table(
  Actual = test_data$Churn,
  Predicted = rf_predictions
)

print(rf_cm)

# Calculate Random Forest performance measures

TN <- rf_cm[1, 1]
FP <- rf_cm[1, 2]
FN <- rf_cm[2, 1]
TP <- rf_cm[2, 2]

rf_accuracy <- (TP + TN) / sum(rf_cm)
rf_sensitivity <- TP / (TP + FN)
rf_specificity <- TN / (TN + FP)
rf_precision <- TP / (TP + FP)
rf_f1 <- 2 * (rf_precision * rf_sensitivity) /
  (rf_precision + rf_sensitivity)

# Display results as percentages

rf_metrics <- c(
  Accuracy = rf_accuracy,
  Sensitivity = rf_sensitivity,
  Specificity = rf_specificity,
  Precision = rf_precision,
  F1_Score = rf_f1
)

round(rf_metrics * 100, 2)

# Calculate ROC curve and AUC

roc_rf <- roc(
  response = test_data$Churn,
  predictor = rf_probabilities[, "1"]
)

auc(roc_rf)

# ============================================================
# 4.4 Deep Learning: Neural Network Classification
# ============================================================

# 4.4.1 Preparing Data for the Neural Network

# Convert training predictors into numerical indicator variables

train_nn_x <- model.matrix(
  Churn ~ . - Customer.Value,
  data = train_data
)[, -1]

# Convert testing predictors in the same way

test_nn_x <- model.matrix(
  Churn ~ . - Customer.Value,
  data = test_data
)[, -1]

dim(train_nn_x)
dim(test_nn_x)

# Calculate means and standard deviations from training data

train_means <- apply(train_nn_x, 2, mean)
train_sds <- apply(train_nn_x, 2, sd)

# Standardise training predictors

train_nn_scaled <- scale(
  train_nn_x,
  center = train_means,
  scale = train_sds
)

# Standardise testing predictors using training values

test_nn_scaled <- scale

round(apply(train_nn_scaled, 2, mean), 3)
round(apply(train_nn_scaled, 2, sd), 3)

# Convert churn target into numerical values

train_nn <- data.frame(
  Churn = as.numeric(as.character(train_data$Churn)),
  train_nn_scaled
)

test_nn <- data.frame(
  Churn = as.numeric(as.character(test_data$Churn)),
  test_nn_scaled
)

str(train_nn)
str(test_nn)

# 4.4.2 Fitting the Neural Network Model

set.seed(123)

nn_model <- neuralnet(
  Churn ~ .,
  data = train_nn,
  hidden = c(3, 3),
  act.fct = "logistic",
  linear.output = FALSE,
  algorithm = "rprop+",
  threshold = 0.5,
  stepmax = 50000,
  lifesign = "minimal"
)
names(nn_model)
nn_model$result.matrix

plot(nn_model, rep = 1)

# 4.4.3 Neural Network Model Evaluation

# Predict churn probabilities for test data

nn_predictions <- compute(
  nn_model,
  test_nn[, -1]
)

# Extract predicted probabilities

nn_probabilities <- nn_predictions$net.result

# Convert probabilities into predicted classes

nn_classes <- factor(
  ifelse(nn_probabilities >= 0.5, 1, 0),
  levels = c(0, 1)
)

# Create confusion matrix

nn_cm <- table(
  Actual = test_nn$Churn,
  Predicted = nn_classes
)

print(nn_cm)

# Calculate neural network performance measures

TN <- nn_cm[1, 1]
FP <- nn_cm[1, 2]
FN <- nn_cm[2, 1]
TP <- nn_cm[2, 2]

nn_accuracy <- (TP + TN) / sum(nn_cm)
nn_sensitivity <- TP / (TP + FN)
nn_specificity <- TN / (TN + FP)
nn_precision <- TP / (TP + FP)

nn_f1 <- 2 * (nn_precision * nn_sensitivity) /
  (nn_precision + nn_sensitivity)

# Display performance measures

nn_metrics <- c(
  Accuracy = nn_accuracy,
  Sensitivity = nn_sensitivity,
  Specificity = nn_specificity,
  Precision = nn_precision,
  F1_Score = nn_f1
)

round(nn_metrics * 100, 2)

# Calculate neural network ROC curve and AUC

roc_nn <- roc(
  response = test_nn$Churn,
  predictor = as.vector(nn_probabilities)
)

auc(roc_nn)

# Predictions from the final logistic regression model

logistic_predictions_clean <- factor(
  ifelse(predicted_probabilities_clean >= 0.5, 1, 0),
  levels = c(0, 1)
)

logistic_cm_clean <- table(
  Actual = test_data$Churn,
  Predicted = logistic_predictions_clean
)

print(logistic_cm_clean)

# Logistic regression predictions without Status

logistic_predictions_no_status <- factor(
  ifelse(predicted_probabilities_final >= 0.5, 1, 0),
  levels = c(0, 1)
)

logistic_cm_no_status <- table(
  Actual = test_data$Churn,
  Predicted = logistic_predictions_no_status
)

print(logistic_cm_no_status)

# Random Forest without Status

set.seed(123)

rf_model_no_status <- randomForest(
  Churn ~ . - Customer.Value - Status,
  data = train_data,
  ntree = 500,
  importance = TRUE
)

print(rf_model_no_status)

# Random Forest predictions without Status

rf_probabilities_no_status <- predict(
  rf_model_no_status,
  newdata = test_data,
  type = "prob"
)

rf_predictions_no_status <- factor(
  ifelse(rf_probabilities_no_status[, "1"] >= 0.5, 1, 0),
  levels = c(0, 1)
)

rf_cm_no_status <- table(
  Actual = test_data$Churn,
  Predicted = rf_predictions_no_status
)

print(rf_cm_no_status)

roc_rf_no_status <- roc(
  response = test_data$Churn,
  predictor = rf_probabilities_no_status[, "1"]
)

auc(roc_rf_no_status)

# Decision tree without Status

set.seed(123)

tree_model_no_status <- rpart(
  Churn ~ . - Customer.Value - Status,
  data = train_data,
  method = "class"
)

print(tree_model_no_status)

# Examine decision tree complexity

printcp(tree_model_no_status)

plotcp(tree_model_no_status)

# Prune decision tree without Status

pruned_tree_no_status <- prune(
  tree_model_no_status,
  cp = 0.019608
)

print(pruned_tree_no_status)

# Plot the pruned decision tree

rpart.plot(pruned_tree_no_status)

# Predict probabilities on test data

tree_probabilities_no_status <- predict(
  pruned_tree_no_status,
  newdata = test_data,
  type = "prob"
)

# Convert probabilities into classifications

tree_predictions_no_status <- factor(
  ifelse(tree_probabilities_no_status[, "1"] >= 0.5, 1, 0),
  levels = c(0, 1)
)

# Generate confusion matrix

tree_cm_no_status <- table(
  Actual = test_data$Churn,
  Predicted = tree_predictions_no_status
)

print(tree_cm_no_status)

roc_tree_no_status <- roc(
  response = test_data$Churn,
  predictor = tree_probabilities_no_status[, "1"]
)

auc(roc_tree_no_status)

# Prepare neural network data without Status

train_nn_x_no_status <- model.matrix(
  Churn ~ . - Customer.Value - Status,
  data = train_data
)[, -1]

test_nn_x_no_status <- model.matrix(
  Churn ~ . - Customer.Value - Status,
  data = test_data
)[, -1]

# Calculate scaling values from training data only

train_means_no_status <- apply(
  train_nn_x_no_status, 2, mean
)

train_sds_no_status <- apply(
  train_nn_x_no_status, 2, sd
)

# Standardise training and test data

train_nn_scaled_no_status <- scale(
  train_nn_x_no_status,
  center = train_means_no_status,
  scale = train_sds_no_status
)

test_nn_scaled_no_status <- scale(
  test_nn_x_no_status,
  center = train_means_no_status,
  scale = train_sds_no_status
)

# Prepare neural network datasets without Status

train_nn_no_status <- data.frame(
  Churn = as.numeric(as.character(train_data$Churn)),
  train_nn_scaled_no_status
)

test_nn_no_status <- data.frame(
  Churn = as.numeric(as.character(test_data$Churn)),
  test_nn_scaled_no_status
)

# Check dimensions

dim(train_nn_no_status)
dim(test_nn_no_status)

# Check structure

str(train_nn_no_status)

# Train neural network without Status

set.seed(123)

nn_model_no_status <- neuralnet(
  Churn ~ .,
  data = train_nn_no_status,
  hidden = c(3, 3),
  act.fct = "logistic",
  linear.output = FALSE,
  algorithm = "rprop+",
  threshold = 0.5,
  stepmax = 50000,
  lifesign = "minimal"
)

# Inspect model results

nn_model_no_status$result.matrix

# Generate predictions from the neural network

nn_predictions_no_status <- compute(
  nn_model_no_status,
  test_nn_no_status[, -1]
)

# Extract predicted probabilities

nn_probabilities_no_status <- nn_predictions_no_status$net.result

# Convert probabilities into class predictions using 0.5 threshold

nn_classes_no_status <- factor(
  ifelse(nn_probabilities_no_status >= 0.5, 1, 0),
  levels = c(0, 1)
)

# Create confusion matrix

nn_cm_no_status <- table(
  Actual = test_nn_no_status$Churn,
  Predicted = nn_classes_no_status
)

nn_cm_no_status

# Calculate neural network performance without Status

TN <- 469
FP <- 11
FN <- 35
TP <- 54

accuracy_nn_no_status <- (TP + TN) / (TP + TN + FP + FN)

sensitivity_nn_no_status <- TP / (TP + FN)

specificity_nn_no_status <- TN / (TN + FP)

precision_nn_no_status <- TP / (TP + FP)

f1_nn_no_status <- 2 * (
  precision_nn_no_status * sensitivity_nn_no_status
) / (
  precision_nn_no_status + sensitivity_nn_no_status
)

# Calculate ROC-AUC

roc_nn_no_status <- roc(
  response = test_nn_no_status$Churn,
  predictor = as.vector(nn_probabilities_no_status)
)

auc_nn_no_status <- auc(roc_nn_no_status)

# Display results

round(c(
  Accuracy = accuracy_nn_no_status,
  Sensitivity = sensitivity_nn_no_status,
  Specificity = specificity_nn_no_status,
  Precision = precision_nn_no_status,
  F1 = f1_nn_no_status,
  AUC = as.numeric(auc_nn_no_status)
), 4)