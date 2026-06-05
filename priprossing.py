import pandas as pd 




def  preprocsse_data(df):

   catgorical_colums =[
        
        "contract_type",
    
        "internet_service"
        
        ]
    

    
   df=pd.get_dummies(
          df,
          
          columns=catgorical_colums,
     
          dtype=int
            
            )
    

   return df 


