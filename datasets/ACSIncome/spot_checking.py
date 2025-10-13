import numpy as np
from ACSIncomeProcessor import ACSIncomeProcessor

def simple_manual_check():

    print("=== SIMPLE MANUAL SPOT CHECK ===")
    print()
    
    # Load processed data
    print("Loading processed data...")
    processor = ACSIncomeProcessor(config='development')
    X, y, X_protected, identifiers = processor.load_data()
    
    print(f"Total processed records: {len(X):,}")
    print()
    
    # First record
    print(" FIRST RECORD:")
    first_serialno = identifiers.iloc[0]['SERIALNO']
    first_sporder = identifiers.iloc[0]['SPORDER'] 
    first_income = np.exp(y[0]) - 1  # Convert back from log
    print(f"   SERIALNO: {first_serialno}")
    print(f"   SPORDER: {first_sporder}")
    print(f"   PINCP: ${first_income:,.0f}")
    print()
    
    # Last record
    print(" LAST RECORD:")
    last_idx = len(X) - 1
    last_serialno = identifiers.iloc[last_idx]['SERIALNO']
    last_sporder = identifiers.iloc[last_idx]['SPORDER']
    last_income = np.exp(y[last_idx]) - 1
    print(f"   SERIALNO: {last_serialno}")
    print(f"   SPORDER: {last_sporder}")
    print(f"   PINCP: ${last_income:,.0f}")
    print()
    
    # 28 random records
    print(" 28 RANDOM RECORDS:")
    np.random.seed()  # For reproducible results
    random_indices = np.random.choice(len(X), size=28, replace=False)
    
    for i, idx in enumerate(random_indices, 1):
        serialno = identifiers.iloc[idx]['SERIALNO']
        sporder = identifiers.iloc[idx]['SPORDER']
        income = np.exp(y[idx]) - 1
        
        print(f"   {i:2d}. SERIALNO: {serialno}, SPORDER: {sporder}, PINCP: ${income:,.0f}")
    
    print()

if __name__ == "__main__":
    simple_manual_check()