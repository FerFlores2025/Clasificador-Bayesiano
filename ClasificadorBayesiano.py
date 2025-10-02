# 1. Importar librerías necesarias

import pandas as pd #es para manejar datos
from sklearn.feature_extraction.text import CountVectorizer # es para trasformar texto en numeros
from sklearn.model_selection import train_test_split #  es para separar datos de entrenamientos y prueba.
from sklearn.naive_bayes import MultinomialNB #es para el clasificador
from sklearn.metrics import accuracy_score, confusion_matrix # es par evaluar datos.

# 2. Crear el dataset
datos = {
    "texto": [
        "El presidente anunció una nueva reforma educativa",
        "Descubren que la vacuna convierte a las personas en robots",
        "La NASA confirma el hallazgo de agua en Marte",
        "Científicos afirman que la Tierra es plana",
        "El ministerio de salud lanza campaña contra el dengue",
        "Celebridades usan crema milagrosa para rejuvenecer 30 años",
        "Se inaugura el nuevo hospital en la ciudad",
        "Estudio revela que comer chocolate cura el cáncer",
        "Gobierno aprueba ley de protección ambiental",
        "Investigadores aseguran que los teléfonos espían nuestros sueños"
    ],
    "etiqueta": [
        "real", "fake", "real", "fake", "real",
        "fake", "real", "fake", "real", "fake"
    ]
}

df = pd.DataFrame(datos)


# 3. Preparar los datos
# Convertimos el texto en una matriz de características (bag of words)
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["texto"])# trasformamos el texto en un bag of words , que cuentacuantas veces aparece cada palabra.
y = df["etiqueta"]

# Dividimos en entrenamiento y prueba (80%-20%) para evaluar el modelo.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# 4. Entrenar el modelo Naive Bayes
modelo = MultinomialNB()# entrena el modelo, es decir se usa para el conteo de datos( palabras).

modelo.fit(X_train, y_train)


# 5. Evaluar el modelo
y_pred = modelo.predict(X_test)

# Precisión total
precision = accuracy_score(y_test, y_pred)
print("Precisión del modelo:", precision)

# Matriz de confusión
matriz = confusion_matrix(y_test, y_pred, labels=["real","fake"])
print("Matriz de confusión:\n", matriz)


# 6. Clasificación de nuevas noticias
nuevas_noticias = [
    "Nuevo estudio demuestra que el café mejora la memoria",
    "Expertos afirman que los gatos pueden hablar con humanos"
]

# Convertimos el texto de nuevas noticias
X_nuevas = vectorizer.transform(nuevas_noticias)

# Predecimos
predicciones = modelo.predict(X_nuevas)

# Mostramos resultados
for noticia, pred in zip(nuevas_noticias, predicciones):
    print(f"'{noticia}' -> {pred}")