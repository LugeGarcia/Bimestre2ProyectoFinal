import streamlit as st
from PIL import Image
from chatbot_logic import generar_respuesta
from classifier_logic import clasificar_imagen

st.set_page_config(
    page_title="Aplicación IA: Prototipo Web",
    page_icon="🤖",
    layout="wide"
)

st.markdown("""
<style>
.main-title {
    font-size: 36px;
    font-weight: bold;
    color: #1F4E79;
}
.subtitle {
    font-size: 18px;
    color: #404040;
}
.info-box {
    background-color: #F2F6FC;
    padding: 15px;
    border-radius: 10px;
    border-left: 5px solid #1F77B4;
}
.warning-box {
    background-color: #FFF4E5;
    padding: 15px;
    border-radius: 10px;
    border-left: 5px solid #FF9900;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">The Scalper TCG Shop</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Prototipo de interfaz desarrollado con Streamlit</div>',
    unsafe_allow_html=True
)

st.divider()

if "historial" not in st.session_state:
    st.session_state.historial = []

tab1, tab2, tab3, tab4 = st.tabs([
    "Clasificador de imágenes",
    "Chatbot inteligente",
    "Explicación técnica",
    "Uso responsable"
])

# ==================== TAB 1 ====================
with tab1:
    st.header("Clasificador de cartas")
    st.markdown("""
    <div class="info-box">
    Sube una imagen de una carta y el modelo la clasificará como <b>Magic</b> o <b>Pokémon</b>.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        archivo = st.file_uploader(
            "Carga una imagen (JPG, JPEG o PNG)",
            type=["jpg", "jpeg", "png"]
        )
        if archivo is not None:
            imagen = Image.open(archivo)
            st.image(imagen, caption="Imagen cargada", use_container_width=True)

            if st.button("Clasificar carta", type="primary"):
                with st.spinner("Analizando imagen..."):
                    clase, confianza, _ = clasificar_imagen(imagen)
                    st.session_state.ultima_prediccion = {
                        "clase": clase,
                        "confianza": confianza
                    }

    with col2:
        st.subheader("Resultado")
        if "ultima_prediccion" in st.session_state and st.session_state.ultima_prediccion:
            pred = st.session_state.ultima_prediccion
            st.metric("Clase", pred["clase"].upper())
            st.metric("Confianza", f"{pred['confianza']*100:.1f}%")

            if pred["confianza"] > 0.8:
                st.success("Clasificación de alta confianza")
            else:
                st.warning("Confianza media / baja")
        else:
            st.info("Sube una imagen y presiona Clasificar.")

# ==================== TAB 2 (CHATBOT REAL) ====================
with tab2:
    st.header("Chatbot de Tienda de Cartas")
    st.markdown("""
    <div class="info-box">
    Asistente virtual para compras, ventas e inscripción a torneos.
    </div>
    """, unsafe_allow_html=True)

    for mensaje in st.session_state.historial:
        with st.chat_message(mensaje["rol"]):
            st.write(mensaje["contenido"])

    entrada = st.chat_input("Escribe tu mensaje...")

    if entrada:
        resultado = generar_respuesta(entrada)
        st.session_state.historial.append({"rol": "user", "contenido": entrada})
        st.session_state.historial.append({
            "rol": "assistant",
            "contenido": resultado["respuesta"]
        })
        st.rerun()

    if st.button("Borrar historial"):
        st.session_state.historial = []
        st.rerun()

# ==================== TAB 3 ====================
with tab3:
    st.header("Explicación técnica")
    st.subheader("Pipeline del clasificador")
    st.markdown("""
    1. El usuario carga una imagen.
    2. Se muestra en la interfaz.
    3. Se puede conectar una función de análisis.
    4. Se presentan los resultados.
    """)

    st.subheader("Pipeline del chatbot")
    st.markdown("""
    1. El usuario escribe un mensaje.
    2. Se detecta la intención (TF-IDF + Naive Bayes).
    3. Se genera una respuesta según la intención.
    4. Se muestra en el chat.
    """)

# ==================== TAB 4 ====================
with tab4:
    st.header("Uso responsable")
    st.markdown("""
    <div class="warning-box">
    Esta aplicación es un prototipo educativo.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    - No cargar información sensible.
    - Los resultados son aproximados.
    - Ideal para probar la interfaz antes de agregar más funcionalidad.
    """)
