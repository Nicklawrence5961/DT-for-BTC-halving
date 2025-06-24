# SOTA Check

FinRL 0.3.7 consolidates data ingestion via the `DataProcessor` class found in
`finrl.meta.data_processor`. The processor dispatches to backend-specific
classes like `processor_ccxt` for cryptocurrency data, replacing older
components such as `BinanceDataDownloader`. This update enables a consistent API
for Yahoo, Alpaca and Binance (using the CCXT exchange interface).

This repository now relies on this unified interface for downloading Binance
price data.
