from services.trainingService import model_training,data_split
from sklearn.metrics import accuracy_score


def model_accuracy():
    FisrtAI = model_training()
    x_test = data_split()[1]
    y_test = data_split()[3]
    
    y_pred = FisrtAI.predict(x_test)
    accuracy = accuracy_score(y_test,y_pred)
    
    percentage = accuracy * 100
    
    return percentage
    