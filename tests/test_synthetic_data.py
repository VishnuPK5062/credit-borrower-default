
import pandas as pd

def test_columns_present():
    df = pd.read_csv('data/loans.csv')
    assert 'default' in df.columns
    assert df.shape[0] > 0
