import numpy as np
import torch
from data_processor import DataProcessor

def check_for_nans():
    print("Initializing DataProcessor...")
    processor = DataProcessor()
    
    print("\nGenerating DataLoaders...")
    train_loader, val_loader, test_loader = processor.get_dataloaders()

    print("\nChecking raw dataframe for NaNs...")
    if processor.df is not None:
        if processor.df.isnull().any().any():
            print("⚠️  WARNING: NaNs found in raw dataframe!")
            cols_with_nans = processor.df.columns[processor.df.isnull().any()].tolist()
            print(f"Columns with NaNs: {cols_with_nans}")
        else:
            print("✓ No NaNs in raw dataframe.")
    else:
        print("⚠️  Dataframe is still None unexpectedly.")
    
    print("\nChecking Training Data for NaNs...")
    has_nan = False
    for i, (X, y) in enumerate(train_loader):
        if torch.isnan(X).any():
            print(f"⚠️  NaNs found in Batch {i} Input (X)!")
            has_nan = True
        if torch.isinf(X).any():
            print(f"⚠️  Infs found in Batch {i} Input (X)!")
            has_nan = True
        if torch.isnan(y).any():
            print(f"⚠️  NaNs found in Batch {i} Target (y)!")
            has_nan = True
            
        if has_nan:
            break
            
    if not has_nan:
        print("✓ No NaNs or Infs found in Training Data (X and y).")
    else:
        print("❌ Data quality check FAILED.")

if __name__ == "__main__":
    check_for_nans()
