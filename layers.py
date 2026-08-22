import numpy as np
import neuron as Neuron

class layer: 
    def __init__(self,num_neurons,inputs_size):
        self.neurons = [Neuron.Neuron(inputs_size) for _ in range(num_neurons) ]

    def forward (self, inputs):
         return np.array([neuron.forward(inputs) for neuron in self.neurons])

    def backward(self,d_outputs, learning_rate):   
        # Get input size from the first neuron's weight shape
        input_size = self.neurons[0].weight.shape[0]
        d_inputs = np.zeros(input_size)
        for i , neuron in enumerate(self.neurons):
            d_inputs += neuron.backward(d_outputs[i], learning_rate)
        return d_inputs


if __name__== "__main__": 
    layer = layer(3,4)
    inputs = np.array([1, 8 , 5, 4 ])

    layer_output = layer.forward(inputs)
    print("layer outputs:", layer_output)
        







