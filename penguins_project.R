# ===== Project 5: Penguin Species Classification =====

# ---------- 0. Setup ----------
setwd("D:/Ahmed Eid Workspace/Ahmed Eid Uni Stuff/3rd year/5th Sem/Statistical Inference/Statistical inference Project/Dataset")   # فولدر الداتا (استخدم / مش \)
pkgs <- c("e1071", "rpart", "rpart.plot", "randomForest", "dplyr")
install.packages(setdiff(pkgs, rownames(installed.packages())))   # يسطّب الناقص بس

library(e1071)         # Naive Bayes + SVM
library(rpart)         # Decision Tree
library(rpart.plot)    # plot the tree
library(randomForest)  # Random Forest
library(dplyr)

# ---------- 1. Import ----------
penguins <- read.csv("penguins.csv")
str(penguins)
colSums(is.na(penguins))                       # NA per column

# ---------- 2. Cleaning + new feature ----------
p <- penguins %>%
  select(-year) %>%                            # not a body measurement
  na.omit() %>%                                # drop rows with NA (344 -> 333)
  mutate(across(c(species, island, sex), as.factor),
         bill_ratio = bill_length_mm / bill_depth_mm)   # new feature
summary(p)

# ---------- 3. Visualization ----------
par(mfrow = c(2, 2))
barplot(table(p$species, p$island), beside = TRUE, legend = TRUE, main = "Species per island")
hist(p$flipper_length_mm, main = "Flipper length", xlab = "mm")
boxplot(body_mass_g ~ species, data = p, main = "Body mass by species", col = 2:4)
plot(p$bill_length_mm, p$bill_depth_mm, col = p$species, pch = 19,
     xlab = "Bill length", ylab = "Bill depth", main = "Bill length vs depth")
legend("topright", levels(p$species), col = 1:3, pch = 19)
par(mfrow = c(1, 1))
pairs(p[, c("bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g")],
      col = p$species, pch = 19)

# ---------- 4. Models ----------
pred <- function(m, d) if (inherits(m, "rpart")) predict(m, d, type = "class") else predict(m, d)

run <- function(f, seed = NULL) {                # one 70/30 split -> accuracy of 4 models
  if (!is.null(seed)) set.seed(seed)
  i <- sample(nrow(p), 0.7 * nrow(p)); train <- p[i, ]; test <- p[-i, ]
  m <- list(NaiveBayes = naiveBayes(f, train), DecisionTree = rpart(f, train, method = "class"),
            SVM = svm(f, train), RandomForest = randomForest(f, train))
  sapply(m, function(x) mean(pred(x, test) == test$species))
}

f_main <- species ~ bill_length_mm + bill_depth_mm + flipper_length_mm + body_mass_g

# confusion matrices + accuracy on one split
set.seed(123)
i <- sample(nrow(p), 0.7 * nrow(p)); train <- p[i, ]; test <- p[-i, ]
models <- list(NaiveBayes = naiveBayes(f_main, train), DecisionTree = rpart(f_main, train, method = "class"),
               SVM = svm(f_main, train), RandomForest = randomForest(f_main, train))
for (n in names(models)) {
  cat("\n==", n, "==\n")
  print(table(Predicted = pred(models[[n]], test), Actual = test$species))
  cat("Accuracy:", mean(pred(models[[n]], test) == test$species), "\n")
}

rpart.plot(models$DecisionTree)                  # the tree
varImpPlot(models$RandomForest)                  # which features matter most

# ---------- 5. Compare models (average of 30 random splits) ----------
round(rowMeans(replicate(30, run(f_main))), 3)

# ---------- 6. Feature impact (add / remove variables) ----------
experiments <- list(
  "All 4 measurements"        = f_main,
  "- bill_length"             = species ~ bill_depth_mm + flipper_length_mm + body_mass_g,
  "- bill_depth"              = species ~ bill_length_mm + flipper_length_mm + body_mass_g,
  "- flipper_length"          = species ~ bill_length_mm + bill_depth_mm + body_mass_g,
  "- body_mass"               = species ~ bill_length_mm + bill_depth_mm + flipper_length_mm,
  "Only bill (length+depth)"  = species ~ bill_length_mm + bill_depth_mm,
  "+ island"                  = species ~ bill_length_mm + bill_depth_mm + flipper_length_mm + body_mass_g + island,
  "+ sex"                     = species ~ bill_length_mm + bill_depth_mm + flipper_length_mm + body_mass_g + sex,
  "+ bill_ratio"              = species ~ bill_length_mm + bill_depth_mm + flipper_length_mm + body_mass_g + bill_ratio)

results <- t(sapply(experiments, function(f) rowMeans(replicate(30, run(f)))))
round(results, 3)
