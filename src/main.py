#!/usr/bin/python3
import time
import os

import importlib
fetch_stock_training_module = importlib.import_module("fetch-stock-training")

FETCH_OHLCV = 0
TRAIN_CNN = 1
PREDICT_PRICE_CNN = 2

Mode = 0


def main():
    print("Starting main function")
    
    if Mode == FETCH_OHLCV:
        
        symbol = 'SOL/USDT:USDT'
        timeframe = "15m"
        number_candles = 100
        
        print("Fetching OHLCV data")
        fetch_stock_training_module.fetch_ohlcv_df(symbol, timeframe, number_candles)
        
        
    elif Mode == TRAIN_CNN:
        train_models_module = importlib.import_module("train-models")
        
        file_path_h5 = "/home/arndt/Development/trading/trading-station-RNN/data/2026-12-17-14 30_timestamp_df_ind_SOL_USDT_USDT_15m.h5"
        
        train_models_module.Train_Model_CNN(file_path_h5)
    
    elif Mode == PREDICT_PRICE_CNN:
        print("Predicting price with CNN")
    else:
        print("No CNN training selected")






if __name__ == "__main__":
    start_of_objdet_py = time.perf_counter()

    main()

    print(f'Total time objdet: {time.perf_counter() - start_of_objdet_py }')