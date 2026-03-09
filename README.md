# Proyecto Telecom X - Parte 2: Predicción de Abandono de Clientes (Churn)

## Propósito del Análisis

El objetivo principal de este proyecto es predecir el abandono (churn) de clientes en la empresa de telecomunicaciones TelecomX. Para ello, se utilizan diversas variables relevantes del cliente y del servicio para identificar patrones y factores que influyen en la decisión de un cliente de cancelar su servicio. La meta es desarrollar modelos predictivos robustos que permitan a la empresa anticipar el churn y diseñar estrategias de retención efectivas.

## Estructura del Proyecto

El proyecto se organiza de la siguiente manera:

*   `TelecomX_Churn_Prediction.ipynb`: El cuaderno principal de Jupyter/Colab que contiene todo el código para el análisis, preprocesamiento de datos, modelado y evaluación.
*   `TelecomX_Data_limpio.csv`: El conjunto de datos preprocesado y limpio, utilizado como entrada para el cuaderno principal.
*   `visualizaciones/`: (Opcional) Carpeta para almacenar gráficos y figuras generadas durante el Análisis Exploratorio de Datos (EDA) o la evaluación del modelo, si se desea exportarlos.

## Descripción del Proceso de Preparación de Datos

El preprocesamiento de los datos fue un paso crucial para asegurar la calidad y la idoneidad de los datos para el modelado:

1.  **Carga de Datos:** El proceso comienza cargando el archivo `TelecomX_Data_limpio.csv` en un DataFrame de Pandas.
2.  **Eliminación de Columnas Irrelevantes:** Se eliminó la columna `ID_Cliente` ya que no aporta valor predictivo y es un identificador único.  
3.  **Clasificación y Codificación de Variables:**
    *   **Variables Categóricas:** Columnas como `Genero`, `Servicio_Internet`, `Contrato`, y `Metodo_Pago` fueron identificadas como categóricas y se codificaron utilizando `OneHotEncoder`. Se optó por `drop='if_binary'` para evitar la multicolinealidad en variables binarias.
    *   **Variables Numéricas:** Columnas como `Antiguedad`, `Cargos_Mensuales`, `Cargos_Totales`, y `Cuentas_Diarias` son de naturaleza numérica.
4.  **Separación de Datos en Características (X) y Variable Objetivo (y):** La columna `Abandono` (Churn) fue designada como la variable objetivo (`y`), mientras que el resto de las columnas (después de la codificación) formaron el conjunto de características (`X`).
5.  **Balanceo de Clases (Oversampling):** La variable objetivo `Abandono` presentaba un desequilibrio significativo (más clientes que no abandonan que clientes que sí lo hacen). Para abordar esto y evitar que los modelos se sesgaran hacia la clase mayoritaria, se aplicó la técnica de `SMOTE` (Synthetic Minority Over-sampling Technique). Esto generó nuevas muestras sintéticas de la clase minoritaria (`Abandono = 1`), balanceando el conjunto de datos.
6.  **Normalización:** Para el modelo `KNeighborsClassifier`, se aplicó `MinMaxScaler` a los datos de entrenamiento para escalar las características a un rango común [0, 1]. Esto es esencial para algoritmos basados en distancia como KNN.
7.  **Separación en Conjuntos de Entrenamiento, Validación y Prueba:** Los datos balanceados se dividieron en tres conjuntos:
    *   **Entrenamiento:** Utilizado para entrenar los modelos.
    *   **Validación:** Utilizado para ajustar hiperparámetros y evaluar el desempeño del modelo durante el desarrollo.
    *   **Prueba:** Mantenido completamente separado y utilizado solo al final para una evaluación imparcial del desempeño final del modelo.

## Justificaciones para las Decisiones de Modelado

Se seleccionaron dos tipos de modelos de aprendizaje automático para la predicción de churn:

*   **RandomForestRegressor:** Elegido por su capacidad para manejar relaciones no lineales, su robustez ante el sobreajuste y su habilidad para proporcionar una medida directa de la importancia de las características. A pesar de ser un regresor, se adaptó para tareas de clasificación binarizando sus predicciones.
*   **KNeighborsClassifier:** Seleccionado como un algoritmo basado en instancia, que es intuitivo y funciona bien en conjuntos de datos donde la relación entre las características y el objetivo es local. Requirió normalización de características debido a su dependencia de las distancias.

La decisión de utilizar la **importancia por permutación** para el modelo KNN se justifica porque los modelos basados en vecinos más cercanos no proporcionan una medida inherente de la importancia de las características, a diferencia de los modelos basados en árboles.

## Ejemplos de Gráficos e Insights Obtenidos (EDA)

Durante el Análisis Exploratorio de Datos (EDA), se generaron varios gráficos para entender la distribución y las relaciones en los datos:

*   **Proporción de Abandono (Churn):** Un gráfico de barras mostró el desequilibrio inicial en la variable objetivo, destacando la necesidad de balanceo de clases.
*   **Mapa de Calor de Correlación:** Un mapa de calor entre las variables numéricas y la variable objetivo `Abandono` reveló relaciones clave. Se observó una correlación positiva con `Cargos_Mensuales` y negativa con `Antiguedad` y `Cargos_Totales`.
*   **Boxplots de `Antiguedad` vs. `Abandono` y `Cargos_Totales` vs. `Abandono`:** Estos gráficos ilustraron visualmente que los clientes con menor antigüedad y `Cargos_Totales` más bajos tienen una mayor propensión al abandono, mientras que los clientes con `Cargos_Mensuales` más altos también tienden a abandonar más.

### Factores Clave de Abandono:

Los análisis de importancia de características de ambos modelos convergieron en que el **tipo de contrato (`Contrato_Month-to-month`)** y la **antigüedad del cliente (`Antiguedad`)** son los predictores más críticos del abandono. Otros factores significativos incluyen el método de pago (`Metodo_Pago_Electronic check`) y el tipo de servicio de internet (`Servicio_Internet_Fiber optic`).

## Instrucciones para Ejecutar el Cuaderno

Para ejecutar este cuaderno en Google Colab o un entorno Jupyter local, siga los siguientes pasos:

1.  **Instalar Bibliotecas Requeridas:**
    Asegúrate de tener las siguientes bibliotecas instaladas. Si usas Colab, la mayoría ya estarán disponibles, pero `imblearn` podría necesitar instalación:
    ```bash
    pip install pandas matplotlib seaborn numpy scikit-learn imbalanced-learn
    ```
2.  **Cargar el Conjunto de Datos:**
    Asegúrate de que el archivo `TelecomX_Data_limpio.csv` se encuentre en la misma ruta que el cuaderno, o actualiza la ruta en el código para que apunte a la ubicación correcta.
    ```python
    import pandas as pd
    datos = pd.read_csv('/content/TelecomX_Data_limpio.csv') # Ajusta la ruta si es necesario
    ```
3.  **Ejecutar el Cuaderno:**
    Ejecuta todas las celdas del cuaderno en orden para replicar el análisis completo, desde la preparación de datos hasta el modelado y la interpretación de los resultados.

Este `README.md` proporciona una guía completa para entender y replicar el proyecto, haciendo que el trabajo sea más accesible y comprensible.