import streamlit as st
import pandas as pd
import joblib


model = joblib.load("model.pkl")

st.set_page_config(
    page_title="Prédiction Admission Étudiant",
    page_icon="🎓",
    layout="centered"
)


st.title("🎓 Système de Prédiction d'Admission")

st.write(
    "Cette application prédit si un étudiant sera "
    "admis ou refusé selon ses performances."
)

st.markdown("---")


st.subheader("📋 Informations de l'étudiant")

heures = st.slider(
    "📚 Heures d'étude",
    min_value=0,
    max_value=15,
    value=5
)

note = st.slider(
    "📝 Note du test",
    min_value=0,
    max_value=20,
    value=10
)

absences = st.slider(
    "🚫 Nombre d'absences",
    min_value=0,
    max_value=20,
    value=2
)

participation = st.slider(
    "🙋 Participation",
    min_value=1,
    max_value=10,
    value=5
)

moyenne = st.slider(
    "📊 Moyenne semestre",
    min_value=0,
    max_value=20,
    value=10
)

st.markdown("---")


if st.button("🔍 Prédire"):
    data = pd.DataFrame({
        "HeuresEtude": [heures],
        "NoteTest": [note],
        "Absences": [absences],
        "Participation": [participation],
        "MoyenneSemestre": [moyenne]
    })

    prediction = model.predict(data)

    proba = model.predict_proba(data)

    st.subheader("📌 Résultat")

    if prediction[0] == 1:
        st.success("✅ L'étudiant sera probablement ADMIS")
    else:
        st.error("❌ L'étudiant sera probablement REFUSÉ")

    st.write(
        f"📈 Probabilité d'admission : "
        f"{proba[0][1]*100:.2f}%"
    )

    st.markdown("---")

    st.subheader("📊 Données utilisées")

    st.dataframe(data)