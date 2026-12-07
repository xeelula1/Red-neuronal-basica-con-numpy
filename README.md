# 🧠 Red Neuronal Básica desde Cero con NumPy

Implementación de una red neuronal artificial construida completamente desde cero utilizando únicamente **Python** y **NumPy**, sin depender de frameworks de alto nivel como PyTorch, TensorFlow o Keras.

## 🎯 Objetivo del Proyecto
El propósito principal de este repositorio es demostrar una comprensión profunda de los fundamentos matemáticos y algorítmicos detrás del *Deep Learning*. Al construir cada componente manualmente, se evidencia el dominio sobre cómo fluyen los datos y cómo aprende realmente un modelo "bajo el capó".

## ⚙️ Características Implementadas
* **Forward Propagation:** Cálculo de las activaciones capa por capa mediante operaciones matriciales.
* **Funciones de Activación:** Implementación de funciones no lineales y sus respectivas derivadas *(ej. ReLU, Sigmoid, Softmax - ajusta según las que usaste)*.
* **Función de Pérdida (Loss Function):** Cálculo del error entre las predicciones y los valores reales *(ej. MSE, Cross-Entropy)*.
* **Backpropagation:** Cálculo manual de los gradientes aplicando la regla de la cadena.
* **Optimización:** Actualización de pesos ($W$) y sesgos ($b$) mediante Descenso del Gradiente (*Gradient Descent*).

## 🛠️ Tecnologías Utilizadas
* **Python 3.x**
* **NumPy** (para álgebra lineal y operaciones vectorizadas)
* *[Agrega aquí si usaste Matplotlib para gráficos o Pandas para cargar datos]*

## 🚀 Cómo ejecutar este proyecto

1. **Clona el repositorio:**
   ```bash
   git clone https://github.com
   cd Red-neuronal-basica-con-numpy
   ```

2. **Instala las dependencias:**
   ```bash
   pip install numpy
   ```

3. **Ejecuta el script principal:**
   ```bash
   python [nombre_de_tu_archivo.py]
   ```

## 📊 Resultados / Ejemplo de Uso
*[Aquí puedes escribir brevemente con qué datos la probaste, por ejemplo: "El modelo fue entrenado para resolver el problema XOR / clasificar dígitos de MNIST, alcanzando una precisión del XX% tras X épocas."]*

---
💡 *Proyecto desarrollado con fines educativos y de demostración técnica.*
