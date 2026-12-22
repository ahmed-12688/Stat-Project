# Penguin species classification

pkgs <- c("e1071", "rpart", "rpart.plot", "randomForest", "dplyr")
new <- setdiff(pkgs, rownames(installed.packages()))
if (length(new) > 0) install.packages(new)

library(e1071)
library(rpart)
library(rpart.plot)
library(randomForest)
library(dplyr)

# ---------- Import ----------
penguins <- read.csv("penguins.csv")
str(penguins)
print(colSums(is.na(penguins)))

# ---------- Cleaning + new feature ----------
p <- penguins %>%
  select(-year) %>%
  na.omit() %>%
  mutate(across(c(species, island, sex), as.factor),
         bill_ratio = bill_length_mm / bill_depth_mm)
print(summary(p))

# ---------- Helper: show a plot and save it as PNG ----------
show_save <- function(file, draw, w = 2000, h = 1500) {
  draw()
  png(file, width = w, height = h, res = 220)
  draw()
  dev.off()
}

# ---------- Visualization ----------
show_save("fig1_eda.png", function() {
  old <- par(mfrow = c(2, 2), mar = c(4, 4, 2, 1))
  barplot(table(p$species, p$island), beside = TRUE, ylim = c(0, 140),
          legend.text = TRUE, args.legend = list(x = "topright", cex = 0.8),
          main = "Species per island")
  hist(p$flipper_length_mm, main = "Flipper length", xlab = "mm")
  boxplot(body_mass_g ~ species, data = p, main = "Body mass by species", col = 2:4)
  plot(p$bill_length_mm, p$bill_depth_mm, col = p$species, pch = 19,
       xlab = "Bill length", ylab = "Bill depth", main = "Bill length vs depth")
  legend("bottomleft", levels(p$species), col = 1:3, pch = 19, cex = 0.8)
  par(old)
})

show_save("fig2_pairs.png", function()
  pairs(p[, c("bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g")],
        col = p$species, pch = 19), h = 1700)

# ---------- Models ----------
pred <- function(m, d) if (inherits(m, "rpart")) predict(m, d, type = "class") else predict(m, d)

fit <- function(f, train) list(
  NaiveBayes   = naiveBayes(f, train),
  DecisionTree = rpart(f, train, method = "class"),
  SVM          = svm(f, train),
  RandomForest = randomForest(f, train))

run <- function(f, seed) {
  set.seed(seed)
  i <- sample(nrow(p), 0.7 * nrow(p))
  train <- p[i, ]; test <- p[-i, ]
  sapply(fit(f, train), function(m) mean(pred(m, test) == test$species))
}

f_main <- species ~ bill_length_mm + bill_depth_mm + flipper_length_mm + body_mass_g

# ---------- One split: confusion matrices ----------
set.seed(123)
i <- sample(nrow(p), 0.7 * nrow(p))
train <- p[i, ]; test <- p[-i, ]
models <- fit(f_main, train)
for (n in names(models)) {
  cat("\n==", n, "==\n")
  yhat <- pred(models[[n]], test)
  print(table(Predicted = yhat, Actual = test$species))
  cat("Accuracy:", mean(yhat == test$species), "\n")
}

show_save("fig3_tree.png", function() rpart.plot(models$DecisionTree), h = 1200)
show_save("fig4_importance.png", function()
  varImpPlot(models$RandomForest, main = "Feature importance"), h = 1100)
print(round(importance(models$RandomForest), 1))

# ---------- Model comparison: 30 splits (same seeds everywhere) ----------
seeds <- 2025 + 1:30
acc <- sapply(seeds, function(s) run(f_main, s))
cat("\nMean accuracy\n"); print(round(rowMeans(acc), 3))
cat("\nStandard deviation\n"); print(round(apply(acc, 1, sd), 3))

# ---------- Feature impact (add / remove variables) ----------
experiments <- list(
  "All 4"         = f_main,
  "- bill length" = species ~ bill_depth_mm + flipper_length_mm + body_mass_g,
  "- bill depth"  = species ~ bill_length_mm + flipper_length_mm + body_mass_g,
  "- flipper"     = species ~ bill_length_mm + bill_depth_mm + body_mass_g,
  "- body mass"   = species ~ bill_length_mm + bill_depth_mm + flipper_length_mm,
  "Bill only"     = species ~ bill_length_mm + bill_depth_mm,
  "+ island"      = update(f_main, . ~ . + island),
  "+ sex"         = update(f_main, . ~ . + sex),
  "+ bill ratio"  = update(f_main, . ~ . + bill_ratio))

results <- t(sapply(experiments, function(f) rowMeans(sapply(seeds, function(s) run(f, s)))))
cat("\nFeature impact\n"); print(round(results, 3))

show_save("fig5_results.png", function() {
  old <- par(mar = c(7, 4, 3, 1))
  barplot(t(results), beside = TRUE, las = 2, ylim = c(0.5, 1.15), xpd = FALSE,
          yaxt = "n", col = 2:5, ylab = "Mean accuracy",
          legend.text = c("NB", "Tree", "SVM", "RF"),
          args.legend = list(x = "top", horiz = TRUE, bty = "n"))
  axis(2, at = seq(0.5, 1, 0.1))
  par(old)
}, h = 1100)

sessionInfo()
