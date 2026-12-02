Market data goes here.

  1440min\A_OHLCV_<symbol>_minutes_1440_<session>.dat   daily bars, one file per symbol
  1min\A_OHLCV_<symbol>_minutes_1_<session>.dat         1-minute bars of the same symbol and session (look-inside-bar)
  slippage.xlsx                                          cost per contract per fill: column A symbol, column B cost

Example: 1440min\A_OHLCV_@ES_minutes_1440_1703-1557.dat with 1min\A_OHLCV_@ES_minutes_1_1703-1557.dat

Check the files with:  dualma.exe check-data --config config\production.ini
