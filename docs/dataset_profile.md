# Dataset Profile — `data/raw/hr_attrition_raw.csv`

> **Notice:** Synthetic HR turnover dataset created for learning and demonstration. Patterns are simulated and must not be interpreted as real-world causal evidence.

## Verified Summary

- **Rows × Columns:** `1,200` × `30` (`0` duplicate rows; `0` duplicate `EmployeeID` values)
- **Target Variable (`Attrition`):** `No` = `970` (`80.83%`), `Yes` = `230` (`19.17%`), `0` nulls
- **Missing Values (`22` cells across `21` rows):** `DistanceFromHome` (`9`), `EnvironmentSatisfaction` (`7`), `MonthlyIncome` (`6`)
- **Excluded Identifier:** `EmployeeID` (`1,200` unique IDs `EMP0001`–`EMP1200`)
- **Observed Domain Anomaly:** `111` rows have `TotalWorkingYears > (Age - 14)` (flagged in inspection reports without silent modification)
- **Key Limitations:** `MonthlyIncome` and `MonthlyRate` use unspecified synthetic units; no hire or termination dates exist, so time-series trends cannot be computed.
