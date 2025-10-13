import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# https://arxiv.org/pdf/2007.08589.pdf
# The study from folktables created many different datasets, between them ACSIncome, 
# that's the one we wanted to use, but it didn't include a continous PINCP target.
# So we created this processor to load the raw data, apply the same filters as ACSIncome,
# and create a continuous target based on PINCP (personal income)
# Folktables uses df_to_numpy to filter and process the data, but it creates a binary target based on a threshold of 50,000 USD,
# so i applied the same filters instead of using the function.
# This is from page 7 of the Folktables paper:
# ACSIncome: predict whether an individual’s income is above $50,000, 
# after filtering the ACS PUMS data sample to only include individuals above the age of 16, 
# who reported usual working hours of at least 1 hour per week in the past year, 
# and an income of at least $100. 
# The threshold of $50,000 was chosen so that this dataset can serve as a replacement to UCI Adult.
# Appendix B.1 has the 10 features used,filters and the protected variables.
# AGEP (Age): Must be greater than 16
# PINCP (Total person’s income): Must be greater than 100 
# WKHP(Usual hours worked per week past 12 months): Must be greater than 0 (I don't know if i agree with this filter, but it's in the paper)
# PWGTP (Person weight (relevant for re-weighting dataset to represent the general US population most accurately)): Must be greater than or equal to 1 (I don't quite understand this)

try:
    from folktables import ACSDataSource, ACSIncome
    FOLKTABLES_AVAILABLE = True
except ImportError:
    print("Folktables not available - check installation")
    FOLKTABLES_AVAILABLE = False

class ACSIncomeProcessor:
    def __init__(self, config='development'):
        # Define state configutrations for scalability
       
        self.configs = {
            'development': ['CA'],
            'benchmark': ['CA', 'NY', 'TX', 'FL', 'PA'],  
            'fairness': ['CA', 'NY', 'TX', 'FL', 'PA', 'AL', 'HI', 'IN']
        }
        self.states = self.configs[config]
        self.config = config
        
    def load_data(self):
        # Load ACS Income data from Folktables, returns X, y (PINCP), X_protected (RAC1P)
        print(f"Loading ACS Income dataset - Config: {self.config}")
        print(f"States: {', '.join(self.states)}")
        
        if not FOLKTABLES_AVAILABLE:
            raise ImportError("Folktables package not available")
        
        # Load Folktables data
        data_source = ACSDataSource(
            survey_year='2018',
            horizon='1-Year', 
            survey='person'
        )
        
        print("Downloading data...")
        acs_data = data_source.get_data(states=self.states, download=True)
        print(f"Raw data downloaded: {len(acs_data):,} records")
        
        # Process data for ML pipeline
        X, y, X_protected, identifiers = self._process_data(acs_data)
        
        print(f"Final dataset ready: {X.shape[0]:,} samples, {X.shape[1]} features")
        return X, y, X_protected, identifiers
    
    def _process_data(self, acs_data):
        
        #Manual processing following exact paper specification#

        print("Processing data...")
        
        # 1. Apply paper filters (Section B.1)
        age_filter = acs_data['AGEP'] > 16
        income_filter = acs_data['PINCP'] > 100
        hours_filter = acs_data['WKHP'] > 0  
        weight_filter = acs_data['PWGTP'] >= 1
        
        combined_filter = age_filter & income_filter & hours_filter & weight_filter
        filtered_data = acs_data[combined_filter].copy()
        
        print(f"   Records after paper filters: {len(filtered_data):,}")
        
        # 2. Extract EXACT 10 features (paper Table 7)
        feature_names = ['AGEP', 'COW', 'SCHL', 'MAR', 'OCCP', 'POBP', 'RELP', 'WKHP', 'SEX', 'RAC1P']
        
        X_raw = filtered_data[feature_names].values
        y_continuous = filtered_data['PINCP'].values
        X_protected = filtered_data['RAC1P'].values
        
        # 3. Save record identifiers for spot checking
        identifiers = filtered_data[['SERIALNO', 'SPORDER']].copy().reset_index(drop=True)
        print(f"   Identifiers saved for {len(identifiers):,} records (academic integrity)")

        # 4. Normalize features (paper: zero-mean, unit-variance)
        scaler = StandardScaler()
        X_normalized = scaler.fit_transform(X_raw)
        
        # 5. Transform target for regression
        y = np.log1p(y_continuous)
        
        return X_normalized, y, X_protected, identifiers



def test_processor(config='development'):

    """Simple test function for the processor"""

    print(f"Testing ACSIncomeProcessor - Config: {config}")
    
    try:
        processor = ACSIncomeProcessor(config=config)
        X, y, X_protected, identifiers = processor.load_data()
        
        print("\nTest successful!")
        print(f"   Final samples: {X.shape[0]:,}")
        print(f"   Identifiers: {identifiers.shape} (SERIALNO + SPORDER)")
        print(f"   Features: {X.shape[1]} (ACSIncome standard)")
        print(f"   Target: Continuous PINCP (log-transformed)")
        print(f"   Protected variables: {X_protected.shape} (RAC1P)")
        print(f"   Ready for symbolic regression")
        
        return True
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_processor('development')