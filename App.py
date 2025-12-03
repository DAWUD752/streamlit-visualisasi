# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Contoh Streamlit: Visualisasi", layout="wide")

st.title("Aplikasi Streamlit — Visualisasi Interaktif")
st.markdown("""
Aplikasi contoh yang memuat dataset sintetis, menampilkan tabel, dan visualisasi:
- Scatter plot (pilih sumbu X dan Y)
- Histogram (pilih kolom)
""")

# --- Data: contoh dataset sintetis (bisa diganti dengan upload file)
@st.cache_data
def make_data(n=150, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "feature_1": rng.normal(0, 1, n),
        "feature_2": rng.normal(5, 2, n),
        "feature_3": rng.normal(-2, 0.8, n),
        "category": rng.choice(["A", "B", "C"], n)
    })
    return df

df = make_data()

# Sidebar controls
st.sidebar.header("Kontrol")
show_data = st.sidebar.checkbox("Tampilkan tabel data", value=True)
n_rows = st.sidebar.slider("Jumlah baris yang ditampilkan (tabel)", min_value=5, max_value=150, value=10)
x_col = st.sidebar.selectbox("Pilih sumbu X (scatter)", options=df.select_dtypes(include=[np.number]).columns, index=0)
y_col = st.sidebar.selectbox("Pilih sumbu Y (scatter)", options=df.select_dtypes(include=[np.number]).columns, index=1)
hist_col = st.sidebar.selectbox("Pilih kolom untuk histogram", options=df.select_dtypes(include=[np.number]).columns, index=0)
show_regression = st.sidebar.checkbox("Tampilkan garis regresi linear (scatter)", value=False)

# Main layout: 2 kolom
col1, col2 = st.columns((2, 1))

with col1:
    st.subheader("Scatter plot")
    st.write(f"Plot `{x_col}` vs `{y_col}`")
    # buat plot matplotlib (Streamlit akan menampilkannya)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(df[x_col], df[y_col])
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f"{x_col} vs {y_col}")
    # opsional: garis regresi sederhana
    if show_regression:
        # hitung koef linear sederhana
        m, b = np.polyfit(df[x_col], df[y_col], deg=1)
        xs = np.linspace(df[x_col].min(), df[x_col].max(), 100)
        ax.plot(xs, m * xs + b)  # tidak menentukan warna
        st.caption(f"Persamaan regresi: y = {m:.3f} x + {b:.3f}")
    st.pyplot(fig)

    st.markdown("---")
    st.subheader("Histogram")
    st.write(f"Histogram kolom `{hist_col}`")
    fig2, ax2 = plt.subplots(figsize=(7, 3.5))
    ax2.hist(df[hist_col], bins=20)
    ax2.set_xlabel(hist_col)
    ax2.set_ylabel("Count")
    st.pyplot(fig2)

with col2:
    st.subheader("Filter & Statistik cepat")
    # filter contoh berdasarkan kategori
    cat_selected = st.multiselect("Pilih kategori (filter)", options=sorted(df["category"].unique()), default=sorted(df["category"].unique()))
    filtered = df[df["category"].isin(cat_selected)]
    st.metric("Jumlah baris (filter aktif)", len(filtered))
    st.write("Statistik deskriptif (filtered):")
    st.dataframe(filtered.describe().T)

# Show table if requested
if show_data:
    st.subheader("Tabel data (preview)")
    st.dataframe(df.head(n_rows))

st.markdown("---")
st.write("Cara ganti dataset: ganti fungsi `make_data()` atau tambahkan `st.file_uploader()` untuk upload CSV.")
