import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title = "Klasifikasi Lemon",
    page_icon = ":lemon:"
)

# load model lemon
model = joblib.load("model_klasifikasi_lemon.joblib")

st.title(":lemon: Klasifikasi Lemon")
st.markdown("Aplikasi machine learning classification untuk memprediksi kualitas lemon")

# input fitur lemon sesuai dataset
berat = st.slider("Berat (gram)", 100.0, 300.0, 150.0)
diameter = st.slider("Diameter (cm)", 4.0, 10.0, 6.0)
tebal_kulit = st.slider("Tebal Kulit (cm)", 0.2, 1.0, 0.5)
kadar_gula = st.slider("Kadar Gula (%)", 8.0, 15.0, 10.0)
asal_daerah = st.selectbox("Asal Daerah", ["Malang", "Boyolali", "Garut"])
warna = st.selectbox("Warna", ["Kuning cerah","Kuning Kehijauan","Hijau pekat"])
musim_panen = st.selectbox("Musim Panen", ["Puncak","Akhir"])

if st.button("Prediksi"):
    data_baru = pd.DataFrame([[berat, diameter, tebal_kulit, kadar_gula, asal_daerah, warna, musim_panen]],
                             columns=["berat","diameter","tebal_kulit","kadar_gula","asal_daerah","warna","musim_panen"])
    prediksi = model.predict(data_baru)[0]
    presentase = max(model.predict_proba(data_baru)[0])
    st.success(f"Model memprediksi **{prediksi}** dengan tingkat keyakinan **{presentase*100:.2f}%**")
    st.snow()

st.divider()
st.caption("Dibuat oleh Khumayroh Balqis Nurhaliza")