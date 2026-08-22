import numpy as np
import layers as layer_module

class redneuronal: 

    def __init__(self):
        self.layers = []
        self.loss_list = []

    def add_layer(self, num_neuronas , input_size):
        if not self.layers:
            self.layers.append(layer_module.layer(num_neuronas,input_size))
        else: 
            previous_output_size = len(self.layers[-1].neurons)
            self.layers.append(layer_module.layer(num_neuronas, previous_output_size))
    
    def forward(self, inputs): 
        for layer in self.layers:
            inputs = layer.forward(inputs)
        return inputs

    def backward(self, loss_gradient, learning_rate): 
        for layer in reversed(self.layers): 
            loss_gradient = layer.backward(loss_gradient,learning_rate)
    
    def train(self, x, y, epochs=1000 , learning_rate= 0.1):
        for epoch in range(epochs):
            loss = 0
            for i in range(len(x)):
                output = self.forward(x[i])
                loss += np.mean((y[i] - output) ** 2)
                loss_gradient = 2 * (output - y[i])
                self.backward(loss_gradient,learning_rate)
            loss /= len(x)
            self.loss_list.append(loss)
            if epoch % 100 == 0:
                print(f"epoch: {epoch}, loss: {loss}")

    def predict(self, x): 
        predictions = []
        for i in range(len(x)):
            predictions.append(self.forward(x[i]))
        return np.array(predictions)


if __name__== "__main__":
    x = np.array([[5,3,8], 
                 [0.5,0.2,0.5],[0.7,0.9,0.8]])
    y = np.array([[0.3,0.6,0.9]]).T

    red = redneuronal()

    red.add_layer(num_neuronas=3 , input_size= 3)
    red.add_layer(num_neuronas=3 , input_size= 3)
    red.add_layer(num_neuronas=1 , input_size= 4)

    #entrenando la red
    red.train(x,y,epochs=100000, learning_rate=0.1)
    
    #el algoritmo predice el valor y , basado en el arreglo de vectores de entrada X
    prediction = red.predict(x)
    print(f"prediccion: {prediction}")

    #y original = [0.3,0.6,0.9]

    #primera prediccion en 1000 iteraciones = [0.59789947][0.60931237][0.6114313 ]

    #prediccion a 10000 iteraciones = [0.30000038][0.60000095][0.89999432]
    #prediccion a 100000 iteraciones =
         












