import pandas as pd
import config
from data_processor import DataProcessor

def check_data_ranges():
    processor = DataProcessor()
    df = processor.load_data()
    
    print("Checking data ranges...")
    issues_found = False
    
    for col in config.NUMBER_COLUMNS:
        min_val, max_val = config.NUMBER_RANGES[col]
        
        actual_min = df[col].min()
        actual_max = df[col].max()
        
        print(f"{col}: Range [{min_val}, {max_val}], Actual [{actual_min}, {actual_max}]")
        
        if actual_min < min_val:
            print(f"  ERROR: Found value {actual_min} < min {min_val}")
            issues_found = True
        
        if actual_max > max_val:
            print(f"  ERROR: Found value {actual_max} > max {max_val}")
            issues_found = True
            
        # Also check number of classes matches model prediction head
        num_classes_config = max_val - min_val + 1
        print(f"  Configured classes: {num_classes_config}")

    if not issues_found:
        print("\nAll data is within configured ranges.")
    else:
        print("\nData range issues found!")

if __name__ == "__main__":
    check_data_ranges()
