import pandas as pd
import os 

def load_data():
   
    current_dir=os.path.dirname(__file__)
    
    file_path = os.path.join(
        current_dir,
        "..",
        "data",
        "customer_churn_synthetic.csv"
    )

    df=pd.read_csv(file_path)

    return df

