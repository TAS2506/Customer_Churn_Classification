# Customer Churn Classification Project
##################################
# Step 1: IMPORTING THE DATASET
##################################

#Installs the required packages if they are not installed
install.packages("tidyverse")
install.packages("rpart")

# Loads the required packages
library(tidyverse)
library(rpart)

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

install.packages("caret")
library(caret)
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
install.packages("pROC")
library(pROC)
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

