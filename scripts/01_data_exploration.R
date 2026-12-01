# Customer Churn Classification Project
##################################
# Step 1: IMPORTING THE DATASET
##################################

#Installs the required packages if they are not installed
install.packages("tidyverse")

# Loads the required packages
library(tidyverse)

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
