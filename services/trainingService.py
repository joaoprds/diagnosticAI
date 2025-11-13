from services.vectorizeService import encode_Y, vectorize
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier as XGBoost

def data_search():
    x = vectorize()
    y = encode_Y()
    return x,y


def data_split():
    x,y = data_search()
    
    x_training,x_test,y_training,y_test = train_test_split(x,y,test_size=0.38,random_state=42)
    return x_training,x_test,y_training,y_test

def model_training():
    x_training = data_split()[0]
    y_training = data_split()[2]
    
    FirstAI = XGBoost()
    FirstAI.fit(x_training,y_training)
    
    return FirstAI