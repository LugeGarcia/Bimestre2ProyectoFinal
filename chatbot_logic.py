import re
import random
import unicodedata
import nltk
from nltk.tokenize import RegexpTokenizer
from nltk.stem import SnowballStemmer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# Descarga forzada y con manejo de errores
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

tokenizer = RegexpTokenizer(r'\w+')
stemmer = SnowballStemmer("spanish")
stop_words = set(stopwords.words('spanish'))

def normalizar_texto(texto):
    if not isinstance(texto, str):
        return ""
    texto = texto.lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = texto.encode("ascii", "ignore").decode("utf-8")
    texto = re.sub(r"[^a-zñ0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

def preprocesar_texto(texto, usar_stemming=True, quitar_stopwords=True):
    texto = normalizar_texto(texto)
    tokens = tokenizer.tokenize(texto)
    if quitar_stopwords:
        tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    if usar_stemming:
        tokens = [stemmer.stem(t) for t in tokens]
    return tokens

intenciones = {
    "inicial": {
        "ejemplos": ["hola", "alo", "buenos dias", "buenas tardes", "buenas noches", "que tal", "necesito ayuda"],
        "respuestas": ["Hola! Te comparto la lista de servicios. ¿Cómo puedo ayudarte? \n *Vender cartas *Comprar Cartas *Inscripcion a Torneo"]
    },
    "cotizar_venta_individual": {
        "ejemplos": ["Quiero vender una carta", "Quiero vender my carta"],
        "respuestas": ["Claro! ¿Qué carta quieres vender? Por favor comparteme el juego, número y la expansión"]
    },
    "cotizar_venta_lista": {
        "ejemplos": ["Quiero vender unas cartas", "Quiero vender mis cartas", "Quiero vender varias cartas"],
        "respuestas": ["Claro! te comparto los precios a los cuales compramos cartas, cuántas cartas quieres vender, de que juego y de cuál expansión?"]
    },
    "compra_producto_cerrado": {
        "ejemplos": ["Quiero comprar producto cerrado", "Quiero comprar producto"],
        "respuestas": ["Claro! ¿Qué producto buscas?"]
    },
    "compra_carta_individual": {
        "ejemplos": ["Quiero comprar una carta", "Quiero comprar esta carta", "Quiero esta carta"],
        "respuestas": ["Si! tiene “x” costo y se encuentra en sucursal"]
    },
    "compra_listado_cartas": {
        "ejemplos": ["Quiero comprar varias cartas", "Quiero comprar estas cartas", "Quiero estas cartas"],
        "respuestas": ["Claro! Por favor comparteme de que juego, el número y la expansión de las cartas que busques comprar"]
    },
    "inscripcion_torneo": {
        "ejemplos": ["Quiero inscribirme a este torneo", "Quiero inscribirme al torneo de hoy"],
        "respuestas": ["Claro, por favor comparteme los siguientes datos:"]
    },
}

def preparar_datos_entrenamiento(intenciones):
    textos, etiquetas = [], []
    for nombre, datos in intenciones.items():
        for ejemplo in datos["ejemplos"]:
            tokens = preprocesar_texto(ejemplo)
            textos.append(" ".join(tokens))
            etiquetas.append(nombre)
    return textos, etiquetas

textos_train, etiquetas_train = preparar_datos_entrenamiento(intenciones)
clasificador = make_pipeline(TfidfVectorizer(), MultinomialNB())
clasificador.fit(textos_train, etiquetas_train)

catalogo_servicios = {
    "torneo": ["torneo", "competencia", "encuentro", "reunion"],
    "compra": ["compra", "adquisicion", "obtencion", "quiero", "solicito", "comprar", "tienes"],
    "venta": ["venta", "tengo", "te interesa", "vendo"]
}

def detectar_entidades(mensaje):
    texto = normalizar_texto(mensaje)
    entidades = {"servicio": "no especificado"}
    for entidad, palabras in catalogo_servicios.items():
        for palabra in palabras:
            if palabra in texto:
                entidades["servicio"] = entidad
                break
    return entidades

def detectar_intencion(mensaje):
    tokens = preprocesar_texto(mensaje)
    mensaje_proc = " ".join(tokens)
    if not mensaje_proc.strip():
        return "desconocida", 0.0
    intencion = clasificador.predict([mensaje_proc])[0]
    confianza = max(clasificador.predict_proba([mensaje_proc])[0])
    if confianza < 0.25:
        return "desconocida", confianza
    return intencion, float(confianza)

def generar_respuesta(mensaje):
    intencion, puntaje = detectar_intencion(mensaje)
    entidades = detectar_entidades(mensaje)
    if intencion == "desconocida":
        respuesta = "No estoy seguro de haber entendido. Puedes preguntarme por compras, ventas o inscripción a torneo."
    else:
        respuesta = random.choice(intenciones[intencion]["respuestas"])
    return {
        "intencion": intencion,
        "puntaje": round(puntaje, 3),
        "entidades": entidades,
        "respuesta": respuesta
    }
