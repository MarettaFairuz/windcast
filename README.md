# WindCast — 8 Model Penelitian

GUI Streamlit berdasarkan ketujuh notebook skripsi yang diberikan. Aplikasi menampilkan hasil eksperimen asli serta melakukan inferensi dengan model yang sudah dilatih. **Paket aplikasi belum memuat hasil penelitian atau bobot model.** Notebook yang diberikan merupakan salinan kode tanpa output eksekusi.

## Tahap 1 — Pastikan hasil masing-masing skenario final
Di Kaggle, buka versi **output** notebook skripsi, bukan notebook IJADIS multi-seed. Pastikan file berikut tersedia (bukan checkpoint optimasi):
- skenario 1: `hasil_skenario_1_zscore.zip` (LSTM dan BiLSTM)
- skenario 2: `hasil_skenario_2.zip` dan `data_vmd_skenario_2.zip`
- GA-LSTM: `hasil_GA_LSTM_ZScore.zip`
- GA-BiLSTM: `hasil_GA_BiLSTM_ZScore.zip`
- VMD-GA-LSTM: `hasil_VMD_GA_LSTM_ZScore.zip`
- VMD-GA-BiLSTM: `hasil_VMD_GA_BiLSTM_ZScore.zip`

Notebook evaluasi menggunakan direktori output Kaggle, bukan ZIP, sesuai cell 7. Hubungkan versi output notebook dan dataset preprocessing yang tepat. Jangan ulangi training jika output final tersedia.

## Tahap 2 — Ekspor paket GUI dari Kaggle
1. Buka `evaluasi-perbandingan-model-prediksi-angin (8)(1).ipynb` yang sama.
2. Jika sesi masih memiliki seluruh variabel dan hasil, tidak perlu run ulang. Jika sesi baru, pastikan seluruh input notebook terhubung dan jalankan evaluator (inferensi/audit, bukan training model). Selesaikan hingga cell terakhir, termasuk analisis tambahan. Audit harus lolos. Jangan mengubah konfigurasi, bobot atau memilih model berdasarkan testing.
3. Buat **satu code cell baru paling bawah**, sesudah analisis kontribusi VMD-BiLSTM. Salin seluruh isi `export_windcast_cell.py` ke cell tersebut dan jalankan.
4. Unduh `WINDCAST_ARTIFACTS_8_MODEL.zip` melalui link hasil cell atau bagian Output. ZIP tersebut mencakup hasil evaluasi, grafik, konfigurasi, source code, bobot delapan model, metadata, serta CSV input hasil preprocessing.
5. Ekstrak ZIP aplikasi WindCast, lalu ekstrak ZIP artefak **di dalam folder WindCast_All_Models**, bukan di folder lain. Struktur harus seperti ini:

```
WindCast_All_Models/
  app.py
  engine.py
  export_windcast_cell.py
  requirements.txt
  artifacts/
    metadata_preprocessing.json
    vmd_config.json
    source_sha256.json
    source/
      lstm_cell.py
      model_lstm.py
      model_bilstm.py
      vmd_scratch.py
    models/
      LSTM/model.weights.h5
      BiLSTM/model.weights.h5
      VMD-LSTM/model.weights.h5
      VMD-BiLSTM/model.weights.h5
      GA-LSTM/model.weights.h5
      GA-BiLSTM/model.weights.h5
      VMD-GA-LSTM/model.weights.h5
      VMD-GA-BiLSTM/model.weights.h5
    data/test_scaled.csv
    results/locked_experiment.json
    results/evaluasi_testing.csv
    ...
```

## Tahap 3 — Jalankan GUI melalui VS Code (Windows)
Buka folder `WindCast_All_Models` via File > Open Folder. Buka Terminal > New Terminal (PowerShell).
Jalankan per baris:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Jika notebook menggunakan versi TensorFlow tertentu, sesuaikan dengan field TensorFlow_Version pada informasi_eksperimen.json dan versi Python yang kompatibel agar bobot dapat dibaca. Streamlit biasanya terbuka di http://localhost:8501. Stop dengan Ctrl+C di terminal.

## Tahap 4 — Menu
- **Dashboard:** model terpilih berdasarkan validation, RMSE validation/testing, ringkasan dan forecasting terakhir.
- **Prediksi:** hasil forecasting yang diekspor atau inferensi baru dengan pilihan tanggal/Jam dari data penelitian. Pilih satu atau seluruh model.
- **Perbandingan:** MAE, RMSE, R² pada validation/testing dan empat horizon.
- **Aktual vs prediksi:** pilih model, subset waktu dan horizon. Training hanya memakai subset visualisasi notebook, bukan seluruh data training.
- **Konfigurasi:** detail model, training loss, konfigurasi VMD, optimasi GA dan konvergensi.
- **Analisis:** generalisasi, ablation, distribusi data, indikasi overfitting, korelasi IMF, kontribusi VMD-BiLSTM, grafik serta audit.

GUI tidak melakukan training ulang. Pilihan tanggal menentukan akhir jendela historis 48 pengamatan berinterval 30 menit. Keluaran 30/60/90/120 menit sesudah origin dalam knot. Masukkan CSV yang sudah dipreprocessing dengan pipeline asli dan format *_scaled.csv, bukan data meteorologi mentah. GUI tidak mengakses data cuaca waktu nyata. Tidak ada angka hasil penelitian buatan ketika artefak belum ada.

## Tahap 5 — Verifikasi sebelum bimbingan
1. Dashboard harus menunjukkan 8 model dan model terpilih berdasarkan validation.
2. Buka Prediksi > Hasil forecasting notebook. Catat hasil 4 horizon.
3. Buka Jalankan inferensi, gunakan test_scaled.csv, pilih origin terakhir sama dengan Waktu_Prediksi pada forecasting_seluruh_model.csv, pilih model yang sama, dan jalankan. Samakan TensorFlow jika bobot tidak kompatibel.
4. Bandingkan keempat nilai dengan hasil notebook (toleransi numerik kira-kira 1e-3 knot + 1e-4 relatif sebagaimana audit reproduksi notebook). Jika berbeda, jangan gunakan hasil sebagai final sebelum investigasi.
5. Bandingkan evaluasi yang tampil dengan CSV penelitian. Pastikan audit, konfigurasi, dan grafik tidak tercampur dari versi model yang berbeda.

Unit test logika: `.venv\Scripts\python.exe -m unittest discover -s tests -v`.
Status paket: kompilasi sintaks dan unit test logika lokal; Streamlit/TensorFlow serta model asli belum tersedia pada lingkungan pembuatan sehingga pengujian end-to-end dilakukan setelah ekspor Kaggle.
