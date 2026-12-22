# COPY SELURUH ISI FILE INI KE CELL CODE PALING AKHIR NOTEBOOK EVALUASI.
# Jalankan hanya setelah semua audit, validation, testing, forecasting, dan analisis tambahan selesai.
from pathlib import Path
import json
import hashlib
import zipfile
from IPython.display import display, FileLink

assert tuple(MODELS) == ("LSTM","BiLSTM","VMD-LSTM","VMD-BiLSTM","GA-LSTM","GA-BiLSTM","VMD-GA-LSTM","VMD-GA-BiLSTM"), "Daftar model berubah."
assert (df_reproduction["Status"] == "Valid").all(), "Audit reproduksi belum berhasil."
assert read_json(OUTPUT_DIR / "locked_experiment.json") == locked_experiment, "Eksperimen belum terkunci."
assert set(summary_testing["Model"]) == set(MODELS), "Testing belum lengkap."

files = {}
def add(src, dest):
    src = Path(src)
    assert src.is_file() and src.stat().st_size > 0, f"File tidak tersedia: {src}"
    assert dest not in files, f"Tujuan ganda: {dest}"
    files[dest] = src

add(DATA_DIR / "metadata_preprocessing.json", "artifacts/metadata_preprocessing.json")
add(VMD_DIR / "vmd_config.json", "artifacts/vmd_config.json")
# test_scaled.csv merupakan format yang digunakan bagian forecasting notebook.
add(DATA_DIR / "test_scaled.csv", "artifacts/data/test_scaled.csv")
for split in ("train", "validation"):
    p = DATA_DIR / f"{split}_scaled.csv"
    if p.is_file(): add(p, f"artifacts/data/{p.name}")

# Gunakan source identik yang sudah diverifikasi pada notebook evaluasi.
source_hash = {}
for name in ("lstm_cell.py", "model_lstm.py", "model_bilstm.py", "vmd_scratch.py"):
    p = (VMD_DIR if name == "vmd_scratch.py" else MODEL_FOLDERS["LSTM"].parent) / name
    add(p, f"artifacts/source/{name}")
    source_hash[name] = sha256_file(p)
    for model in MODELS:
        if name == "vmd_scratch.py" and "VMD" not in model:
            continue
        assert sha256_file(MODEL_FOLDERS[model].parent / name) == source_hash[name], f"Source berbeda: {model}/{name}"

required_model = ("model.weights.h5", "model_config.json", "informasi_training.json",
                  "training_history.csv", "prediksi_validation.csv", "evaluasi_validation.csv")
optional_model = ("best_kandidat.json", "riwayat_generasi.csv", "riwayat_kandidat.csv",
                  "training_loss.png", "konvergensi_ga.png", "konvergensi_rmse.png")
for model, folder in MODEL_FOLDERS.items():
    assert sha256_file(folder / "model.weights.h5") == locked_experiment["Models"][model]["Weights_SHA256"]
    assert read_json(folder / "model_config.json") == locked_experiment["Models"][model]["Config"]
    for name in required_model:
        add(folder/name, f"artifacts/models/{model}/{name}")
    for name in optional_model:
        if (folder/name).is_file():
            add(folder/name, f"artifacts/models/{model}/{name}")
    add(folder.parent/"informasi_eksperimen.json", f"artifacts/models/{model}/informasi_eksperimen.json")
    # Simpan seri training subset yang sudah dihitung oleh bagian visualisasi notebook.
    if "train_predictions" in globals():
        train_predictions[model].to_csv(OUTPUT_DIR/f"prediksi_training_subset_{model}.csv", index=False)

# Ringkasan khusus skenario, termasuk sequential search / audit IMF, tanpa dataset dan checkpoint.
scenario_roots = {"1":S1_DIR, "2":S2_DIR, "3A":S3A_DIR, "3B":S3B_DIR, "4A":S4A_DIR, "4B":S4B_DIR}
for sid, directory in scenario_roots.items():
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in (".csv",".png",".json"):
            add(path, f"artifacts/scenarios/{sid}/{path.name}")

# Termasuk hasil analisis tambahan sesudah cell ZIP lama.
for name in ("evaluasi_validation.csv","ringkasan_validation.csv","evaluasi_testing.csv","ringkasan_testing.csv",
             "forecasting_seluruh_model.csv","forecasting_model_terpilih.csv","locked_experiment.json",
             "analisis_generalisasi.csv","ablation_analysis.csv","karakteristik_training.csv",
             "analisis_indikasi_overfitting.csv","statistik_distribusi_dataset.csv","analisis_korelasi_imf.csv",
             "analisis_kontribusi_vmd_bilstm.csv"):
    assert (OUTPUT_DIR/name).is_file(), f"Selesaikan semua cell evaluasi: {name}"
for model in MODELS:
    assert (OUTPUT_DIR/f"prediksi_testing_{model}.csv").is_file()
for path in sorted(OUTPUT_DIR.iterdir()):
    if path.is_file() and path.suffix.lower() in (".csv",".png",".json"):
        add(path, f"artifacts/results/{path.name}")

target = Path("/kaggle/working/WINDCAST_ARTIFACTS_8_MODEL.zip")
with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED) as z:
    for dest, path in files.items():
        z.write(path,dest)
    z.writestr("artifacts/source_sha256.json",json.dumps(source_hash,indent=2))
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
print("EXPORT GUI LENGKAP:", target, "|", round(target.stat().st_size / 1024**2, 2), "MB")
display(FileLink(str(target)))
