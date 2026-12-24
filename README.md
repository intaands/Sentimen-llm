# SentimenLLM · PRDECT-ID (Streamlit)

Dashboard sederhana untuk hasil klasifikasi sentimen ulasan e-commerce Indonesia (3 LLM × zero/3/5-shot, 500 ulasan uji).
Fitur: pencarian ulasan + prediksi 9 konfigurasi, tabel & grafik hasil, uji McNemar, dan contoh penggunaan.

```
pip install -r requirements.txt
streamlit run app.py
```

Struktur: `app.py`, `requirements.txt`, `.streamlit/config.toml` (tema), `data/` (prediksi per ulasan),
`results/` (hasil evaluasi dari capsule Code Ocean).

Deploy: upload SEMUA isi folder ini (termasuk folder tersembunyi `.streamlit`) ke repo GitHub dengan `app.py` di akar,
lalu di share.streamlit.io pilih repo itu, Main file path = `app.py`.
