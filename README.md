# 📈 Quantitative Factor Analysis & Backtesting Framework

A comprehensive quantitative factor analysis toolkit for constructing, testing, and evaluating alpha factors in equity markets. This framework provides an end-to-end solution from factor construction to strategy backtesting.

## 🌟 Features

### Factor Construction
- Calculate technical factors based on historical price data
- Built-in 5-day momentum factor implementation
- Easy to extend with custom factor logic

### Data Processing
- **Automatic Filtering**: Remove ST stocks, suspended stocks, and newly listed stocks (< 60 days)
- **Efficient Storage**: Leverage Parquet format for fast data loading
- **Multi-source Integration**: Merge price data with auxiliary datasets (ST status, industry classification, suspension info)

### Factor Analysis
- **Standardization**: Z-score and MinMax normalization methods
- **Neutralization**: Industry and market-cap neutralization to eliminate style biases
- **IC Metrics**: Rank IC, ICIR, t-statistics, and p-values
- **Layered Backtesting**: Quintile-based performance evaluation

### Visualization
- Cumulative return plots for factor groups
- Easy-to-interpret backtest results

## 📋 Requirements
```python
pandas
numpy
scipy
statsmodels
scikit-learn
matplotlib
pyarrow  # for parquet support
```

## 🚀 Quick Start

### 1. Data Preparation

Prepare your data files in Parquet format:
- `daily_data.parquet`: Daily OHLC prices and market value
- `st.parquet`: ST stock status
- `industry.parquet`: Industry classification
- `停牌.parquet`: Suspension information

### 2. Run Analysis
```python
python factor_analysis.py
```

### 3. Output

The script will output:
- Mean IC and IC standard deviation
- ICIR (Information Coefficient Information Ratio)
- t-statistic and p-value
- Cumulative return plot for each factor quintile

## 📊 Methodology

### Factor Calculation
The default factor is a 5-day momentum indicator:
```
factor = close_price(t) / close_price(t-5) - 1
```

### Return Calculation
Forward 2-day return:
```
return = open_price(t+2) / open_price(t+1) - 1
```

### Standardization
Two methods available:
- **Z-score**: `(x - mean) / std`
- **MinMax**: `(x - min) / (max - min)`

### Neutralization
OLS regression to remove industry and market-cap effects:
```
factor_neutralized = factor - predicted_factor
```

### IC Analysis
Spearman rank correlation between factor values and future returns, calculated cross-sectionally for each date.

## 🔧 Customization

### Add Custom Factors

Modify the factor calculation section:
```python
daily_data['factor'] = daily_data.groupby('code')['close'].transform(
    lambda x: YOUR_FACTOR_LOGIC
)
```

### Adjust Backtesting Parameters

Change the number of quantile groups:
```python
cum_ret = layer_backtest(data_z, n=10)  # 10 groups instead of 5
```

### Use Different Standardization
```python
data_mm = standardize(data.copy(), 'minmax')  # Use MinMax instead of Z-score
```

## 📈 Example Output
```
Mean IC: 0.0234
IC Std: 0.1456
ICIR: 0.1607
t-value: 3.2451, p-value: 0.0012
```

A positive Mean IC with significant t-statistic indicates the factor has predictive power.

## 🛠️ Project Structure
```
.
├── factor_analysis.py          # Main analysis script
├── daily_data.parquet           # Price and market value data
├── st.parquet                   # ST stock status
├── industry.parquet             # Industry classification
└── 停牌.parquet                 # Suspension information
```

## 📝 Notes

- Data paths are currently hardcoded. Update the file paths in the script to match your directory structure.
- The framework assumes Chinese stock market data format. Adjust column names for other markets.
- Stocks with less than 60 trading days since listing are automatically filtered out.

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Add new factor implementations
- Improve performance optimization
- Enhance visualization capabilities
- Add unit tests

## 📄 License

This project is open source and available under the MIT License.

## 🔗 References

- Factor investing methodology
- Quantitative portfolio management
- Statistical analysis in finance

## ⚠️ Disclaimer

This framework is for research and educational purposes only. Past performance does not guarantee future results. Always conduct thorough research and risk assessment before making investment decisions.
