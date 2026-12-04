# ============================================================
# California Hospitality Employment: Time Series Forecasting
# ============================================================
# install.packages(c("tidyverse","lubridate","forecast","tseries","gridExtra"))

library(tidyverse)
library(lubridate)
library(forecast)
library(tseries)
library(gridExtra)

# ---------- 1. Load & prepare ----------
df <- read_csv("data/HospitalityEmployees.csv", show_col_types = FALSE) %>%
  mutate(Date = mdy(Date))            # dates are M/D/YYYY

glimpse(df)
summary(df$Employees)
stopifnot(sum(is.na(df$Employees)) == 0)

# Convert to ts object (monthly, frequency = 12)
y <- ts(df$Employees, start = c(1990, 1), frequency = 12)

# ---------- 2. Exploratory analysis ----------
autoplot(y) +
  labs(title = "California Hospitality Employees",
       y = "Employees (thousands)", x = NULL) +
  theme_minimal()

# Seasonal views
ggseasonplot(y, year.labels = FALSE) + theme_minimal() +
  labs(title = "Seasonal plot")
ggsubseriesplot(y) + theme_minimal() +
  labs(title = "Seasonal subseries plot")

# Is seasonal variation growing with the level? (decides additive vs multiplicative)
ggplot(df, aes(Date, Employees)) + geom_line() + theme_minimal()

# ---------- 3. Decomposition ----------
stl_fit <- stl(y, s.window = "periodic", robust = TRUE)
autoplot(stl_fit) + labs(title = "STL decomposition")

# Strength of trend and seasonality (Hyndman's measures)
Tt <- trendcycle(stl_fit); St <- seasonal(stl_fit); Rt <- remainder(stl_fit)
F_trend  <- max(0, 1 - var(Rt) / var(Tt + Rt))
F_season <- max(0, 1 - var(Rt) / var(St + Rt))
cat("Trend strength:", round(F_trend, 3),
    "| Seasonal strength:", round(F_season, 3), "\n")

# ---------- 4. Stationarity ----------
adf.test(y)                          # H0: non-stationary
kpss.test(y)                         # H0: stationary
ndiffs(y)                            # suggested regular differences
nsdiffs(y)                           # suggested seasonal differences

ggtsdisplay(diff(diff(y, lag = 12)), main = "Seasonally + regularly differenced")

# ---------- 5. Train / test split ----------
# Hold out the last 24 months (2017-2018)
train <- window(y, end   = c(2016, 12))
test  <- window(y, start = c(2017, 1))
h <- length(test)

# ---------- 6. Candidate models ----------
lambda <- BoxCox.lambda(train)       # variance stabilisation check
cat("Box-Cox lambda:", round(lambda, 3), "\n")

m_snaive <- snaive(train, h = h)                       # benchmark
m_ets    <- forecast(ets(train), h = h)                # ETS
m_arima  <- forecast(auto.arima(train, lambda = lambda,
                                stepwise = FALSE,
                                approximation = FALSE), h = h)  # SARIMA
m_stlets <- forecast(stlf(train, lambda = lambda), h = h)       # STL + ETS
m_tbats  <- forecast(tbats(train), h = h)              # TBATS

# Inspect the selected models
ets(train)
auto.arima(train, lambda = lambda, stepwise = FALSE, approximation = FALSE)

# ---------- 7. Accuracy comparison on the test set ----------
acc <- rbind(
  SeasonalNaive = accuracy(m_snaive, test)["Test set", ],
  ETS           = accuracy(m_ets,    test)["Test set", ],
  SARIMA        = accuracy(m_arima,  test)["Test set", ],
  STL_ETS       = accuracy(m_stlets, test)["Test set", ],
  TBATS         = accuracy(m_tbats,  test)["Test set", ]
)
acc <- round(acc[, c("RMSE", "MAE", "MAPE", "MASE")], 3)
print(acc[order(acc[, "RMSE"]), ])

autoplot(window(y, start = 2014)) +
  autolayer(m_snaive$mean, series = "Seasonal naive") +
  autolayer(m_ets$mean,    series = "ETS") +
  autolayer(m_arima$mean,  series = "SARIMA") +
  autolayer(m_stlets$mean, series = "STL+ETS") +
  autolayer(m_tbats$mean,  series = "TBATS") +
  labs(title = "Forecasts vs. actuals (hold-out 2017-2018)",
       y = "Employees (thousands)", x = NULL) +
  theme_minimal()

# ---------- 8. Rolling-origin cross-validation (more robust than one split) ----------
cv_fun <- function(model_fun) {
  e <- tsCV(y, model_fun, h = 12, initial = 240)       # start with 20 years
  sqrt(colMeans(e^2, na.rm = TRUE))                    # RMSE by horizon
}
f_ets    <- function(x, h) forecast(ets(x), h = h)
f_arima  <- function(x, h) forecast(auto.arima(x), h = h)
f_snaive <- function(x, h) snaive(x, h = h)

cv_res <- tibble(
  horizon = 1:12,
  SeasonalNaive = cv_fun(f_snaive),
  ETS           = cv_fun(f_ets),
  SARIMA        = cv_fun(f_arima)     # may take a few minutes
)
cv_res %>% pivot_longer(-horizon, names_to = "Model", values_to = "RMSE") %>%
  ggplot(aes(horizon, RMSE, colour = Model)) + geom_line() + theme_minimal() +
  labs(title = "Rolling-origin CV RMSE by forecast horizon")

# ---------- 9. Residual diagnostics (best model; change as needed) ----------
best_fit <- auto.arima(y, lambda = BoxCox.lambda(y),
                       stepwise = FALSE, approximation = FALSE)
checkresiduals(best_fit)             # ACF, histogram, Ljung-Box test

# ---------- 10. Final forecast: refit on ALL data, forecast 24 months ----------
final_fc <- forecast(best_fit, h = 24, level = c(80, 95))

autoplot(final_fc) +
  labs(title = "Forecast: California Hospitality Employees (2019-2020)",
       y = "Employees (thousands)", x = NULL) +
  theme_minimal()

print(final_fc)

# Save outputs
dir.create("output", showWarnings = FALSE)
write_csv(as_tibble(final_fc) %>% mutate(Month = seq(ymd("2019-01-01"), by = "month", length.out = 24)),
          "output/forecast_2019_2020.csv")