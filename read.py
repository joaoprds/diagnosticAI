from services.datasetService import create_dataframe
from services.vectorizeService import vectorize, encode_Y
from services.accuracyService import model_accuracy
from services.saveModelService import save_vetorizador, save_encoderY,save_model

def save_model_FirstAI():
    save_model()

def save_encodeY():
    save_encoderY()

def save_vetorizador_FirstAI():
    save_vetorizador()

def prints():
    df = create_dataframe()
    return df
    

def prints_vetorize():
    x_tfidf = vectorize()
    print(x_tfidf)
    
def print_encodeY():
    Y_encoded = encode_Y()
    print(Y_encoded)
    
def accuracy_model_print():
    accuracy = model_accuracy()
    print(f"Accuracy model: {accuracy}%")
    


if __name__ == "__main__":
    #df = prints()
    #print(df["diagnostico"].value_counts())
    #print_encodeY()
    #accuracy_model_print()
    #save_vetorizador_FirstAI()
    #save_encoderY()
    save_model_FirstAI()
