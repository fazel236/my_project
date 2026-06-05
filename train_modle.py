import pandas as pd 

from sklearn.model_selection import train_test_split

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

from sklearn.preprocessing import StandardScaler

from sklearn.metrics  import accuracy_score


from priprossing import preprocsse_data
from data_loader import load_data 

import joblib
import os



df=load_data()

df=preprocsse_data(df)




def train():
        
        
        x=df.drop("churn",axis=1)
        
        y=df["churn"]
        
        
        
        
        x_train,x_test,y_train,y_test=train_test_split(
                
                x,
                y,
                test_size=0.2,
                random_state=42



        )


        scaler=StandardScaler()
    
        x_train=scaler.fit_transform(x_train)
        x_test=scaler.transform(x_test)




        
        
        modle_logestic=LogisticRegression()

        modle_svc=SVC()
    
        
        
        
        
        
        
        
        modle_logestic.fit(x_train,y_train)

        modle_svc.fit(x_train,y_train)





        return modle_logestic,modle_svc,x_test,y_test,scaler





def evaluation(modle,x_test,y_test):
        
     
     y_pred=modle.predict(x_test)

     acc_modle=accuracy_score(y_true=y_test,y_pred=y_pred)



     return acc_modle



 
if __name__ == "__main__":
    model_logistic, model_svc, X_test, y_test, scaler = train()
    
    acc_log = evaluation(model_logistic, X_test, y_test)
    acc_svc = evaluation(model_svc, X_test, y_test)
    
    print(f"Logistic Regression Accuracy: {acc_log}")
    print(f"SVM Accuracy: {acc_svc}")

    os.makedirs('models', exist_ok=True)
    
   
    joblib.dump(model_logistic, 'models/logistic_model.pkl')
    joblib.dump(model_svc, 'models/svc_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    
    print("مدل‌ها و اسکیلر با موفقیت در پوشه models ذخیره شدند.")
