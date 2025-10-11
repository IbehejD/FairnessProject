# File to explore Folktables ACSIncome dataset and show key columns and stats

from folktables import ACSDataSource
import pandas as pd

def explore_acs_data():
    """Simple exploration of ACS Income data"""
    print("=== ACS INCOME DATA EXPLORATION ===")
    print()
    
    # Load California data (small for quick exploration)
    print("Loading California ACS data...")
    data_source = ACSDataSource(survey_year='2018', horizon='1-Year', survey='person')
    data = data_source.get_data(states=['CA'], download=True)
    
    print(f"Raw data: {len(data):,} records")
    print(f"Columns: {len(data.columns)}")
    print()
    
    # Show key columns
    print("🔍 KEY COLUMNS:")
    key_cols = ['SERIALNO', 'SPORDER', 'AGEP', 'PINCP', 'RAC1P', 'SEX', 'WKHP']
    for col in key_cols:
        unique_vals = data[col].nunique()
        print(f"   {col}: {unique_vals:,} unique values")
    print()
    
    # Basic income stats
    valid_income = data[data['PINCP'] > 0]['PINCP']
    print("💰 INCOME STATISTICS (PINCP):")
    print(f"   Records with income: {len(valid_income):,}")
    print(f"   Min income: ${valid_income.min():,}")
    print(f"   Max income: ${valid_income.max():,}")
    print(f"   Median income: ${valid_income.median():,}")
    print()
    
    # Show filters that will be applied
    print("📋 PAPER FILTERS PREVIEW:")
    age_ok = len(data[data['AGEP'] > 16])
    income_ok = len(data[data['PINCP'] >= 100])
    hours_ok = len(data[data['WKHP'] > 0])
    
    print(f"   AGEP > 16: {age_ok:,} records")
    print(f"   PINCP >= 100: {income_ok:,} records") 
    print(f"   WKHP > 0: {hours_ok:,} records")
    print()

if __name__ == "__main__":
    explore_acs_data()
