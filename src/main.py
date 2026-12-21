#!/usr/bin/python3
import time
import os
import h5py
import pandas as pd

import importlib
fetch_stock_training_module = importlib.import_module("fetch-stock-price-data")

FETCH_OHLCV = 0
TRAIN_CNN = 1
PREDICT_PRICE_CNN = 2
CHECK_DATA = 3
EVAL_MODEL = 4


#Mode = FETCH_OHLCV
Mode = TRAIN_CNN
#Mode = CHECK_DATA


def main():
    print("Starting main function")
    
    if Mode == FETCH_OHLCV:
        print("Fetching OHLCV data")
               
        symbol = 'SOL/USDT:USDT'
        timeframe = "15m"
        number_candles = 1000
 
        file_path_h5 = fetch_stock_training_module.fetch_ohlcv_df(symbol, timeframe, number_candles)
        
        print(f"Fetched OHLCV data saved to: {file_path_h5}")
        
    elif Mode == TRAIN_CNN:
        train_models_module = importlib.import_module("train-models")

        # latest H5 file in the data directory
        data_dir = "/home/arndt/Development/trading/trading-station-RNN/data"
        h5_files = [
            os.path.join(data_dir, filename)
            for filename in os.listdir(data_dir)
            if filename.lower().endswith(".h5")
            and os.path.isfile(os.path.join(data_dir, filename))
        ]
        if not h5_files:
            raise FileNotFoundError(f"No .h5 files found in {data_dir}")
        file_path_h5 = max(h5_files, key=os.path.getmtime)
        print(f"Using newest H5 file: {file_path_h5}")

        train_models_module.Train_Model_CNN(file_path_h5)
    
    elif Mode == PREDICT_PRICE_CNN:
        print("Predicting price with CNN")
        
    elif Mode == CHECK_DATA:
        
        print("Checking data")
        h5_file = "/home/arndt/Development/trading/trading-station-RNN/data/2026-12-18-12 45_timestamp_df_price_data_SOL_USDT_USDT_15m.h5"
        with h5py.File(h5_file, "r") as h5:
            data = pd.DataFrame({name: h5[name][:] for name in h5})
        data["timestamp"] = pd.to_datetime(data["timestamp"], unit="ns", utc=True)
        for line in data.to_string().splitlines():
            print(line)

    elif Mode == EVAL_MODEL:
        print("Evaluating model")
        eval_models_module = importlib.import_module("eval-models")
        eval_models_module.Eval_Model_CNN()


if __name__ == "__main__":
    start_of_objdet_py = time.perf_counter()

    main()

    print(f'Total time objdet: {time.perf_counter() - start_of_objdet_py }')
    