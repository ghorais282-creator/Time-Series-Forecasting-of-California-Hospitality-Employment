# ============================================================
# California Hospitality Employment: Time Series Forecasting
# ============================================================
# install.packages(c("forecast","tseries"))

library(forecast)
library(tseries)

# ---------- 1. Load & prepare ----------
df <- read_csv("data/HospitalityEmployees.csv", show_col_types = FALSE) %>%
  mutate(Date = mdy(Date))            # dates are M/D/YYYY

glimpse(df)
summary(df$Employees)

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

m_ets    <- forecast(ets(train), h = h)                # ETS
m_arima  <- forecast(auto.arima(train, lambda = lambda,
                                stepwise = FALSE,
                                approximation = FALSE), h = h)  # SARIMA
m_stlets <- forecast(stlf(train, lambda = lambda), h = h)       # STL + ETS

# Inspect the selected models
ets(train)
auto.arima(train, lambda = lambda, stepwise = FALSE, approximation = FALSE)

# ---------- 7. Accuracy comparison on the test set ----------
acc <- rbind(
  ETS           = accuracy(m_ets,    test)["Test set", ],
  SARIMA        = accuracy(m_arima,  test)["Test set", ],
  STL_ETS       = accuracy(m_stlets, test)["Test set", ]
)
acc <- round(acc[, c("RMSE", "MAE", "MAPE", "MASE")], 3)
print(acc[order(acc[, "RMSE"]), ])

autoplot(window(y, start = 2014)) +
  autolayer(m_ets$mean,    series = "ETS") +
  autolayer(m_arima$mean,  series = "SARIMA") +
  autolayer(m_stlets$mean, series = "STL+ETS") +
  labs(title = "Forecasts vs. actuals (hold-out 2017-2018)",
       y = "Employees (thousands)", x = NULL) +
  theme_minimal()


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
