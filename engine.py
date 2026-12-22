"""Inference using exact notebook exports. No fitting or optimizer search."""
from pathlib import Path
import hashlib, json, sys, importlib
import numpy as np
import pandas as pd

MODELS = ("LSTM","BiLSTM","VMD-LSTM","VMD-BiLSTM","GA-LSTM","GA-BiLSTM","VMD-GA-LSTM","VMD-GA-BiLSTM")
HORIZONS = (30,60,90,120)
WINDOW = 48

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""): h.update(b)
    return h.hexdigest()

def read_contract(root):
    root = Path(root)
    meta = read_json(root/"metadata_preprocessing.json")
    lock = read_json(root/"results"/"locked_experiment.json")
    vmd = read_json(root/"vmd_config.json")
    feats = meta["fitur_full_model"]
    if (meta.get("normalisasi_input")!="zscore" or meta.get("normalisasi_target")!="minmax"
        or len(feats)!=25 or len(set(feats))!=25 or meta["target_model"] not in feats
        or meta.get("panjang_input")!=WINDOW or tuple(meta["horizon_menit"])!=HORIZONS
        or tuple(lock["Horizons"])!=HORIZONS or set(lock["Models"])!=set(MODELS)
        or lock["Selected_Model"] not in MODELS):
        raise ValueError("Metadata tidak sesuai dengan eksperimen final delapan model.")
    conf=vmd["config"]
    if (conf["K"]!=8 or conf["alpha"]!=500 or conf["window"]!=WINDOW
        or conf["mirror"] is not True or vmd.get("testing_used") is not False
        or vmd.get("metode_penentuan_parameter")!="Sequential Parameter Search"):
        raise ValueError("Konfigurasi VMD tidak sesuai notebook evaluasi.")
    if vmd.get("fitur_vmd") != [f"IMF_{i}" for i in range(1,9)] + [f for f in feats if f != meta["target_model"]]:
        raise ValueError("Urutan 32 fitur hasil fusion berbeda dari metadata VMD.")
    if sha256(root/"metadata_preprocessing.json")!=lock["Dataset_SHA256"]["metadata_preprocessing.json"]:
        raise ValueError("Metadata preprocessing tidak sesuai locked_experiment.")
    return meta, lock, vmd

def ready_windows(frame, meta):
    features=meta["fitur_full_model"]
    required={"timestamp","tersedia_sejak","gap_panjang",*features}
    missing=required-set(frame.columns)
    if missing: raise ValueError("Kolom wajib belum ada: "+", ".join(sorted(missing)))
    df=frame.copy()
    df["timestamp"]=pd.to_datetime(df["timestamp"],errors="raise")
    df["tersedia_sejak"]=pd.to_datetime(df["tersedia_sejak"],errors="raise")
    df=df.sort_values("timestamp").reset_index(drop=True)
    if df["timestamp"].isna().any() or df["timestamp"].duplicated().any():
        raise ValueError("Timestamp harus valid dan unik.")
    x=df[features].apply(pd.to_numeric,errors="raise").to_numpy(dtype=np.float32)
    gap=pd.to_numeric(df["gap_panjang"],errors="coerce").to_numpy()
    stamps=df["timestamp"].to_numpy(dtype="datetime64[ns]")
    availability=df["tersedia_sejak"].to_numpy(dtype="datetime64[ns]")
    valid=[]
    for i in range(WINDOW-1,len(df)):
        lo=i-WINDOW+1
        t=stamps[lo:i+1]
        a=availability[lo:i+1]
        if (np.all(np.diff(t)==np.timedelta64(30,"m")) and np.all(gap[lo:i+1]==0)
            and np.isfinite(x[lo:i+1]).all() and not np.isnat(a).any() and np.all(a<=stamps[i])):
            valid.append(i)
    return df,x,valid

def make_window(x, i):
    out=x[i-WINDOW+1:i+1]
    if out.shape != (WINDOW,25) or not np.isfinite(out).all():
        raise ValueError("Input wajib (48,25) dan bebas NaN/Inf.")
    return out[None,:,:]

def inverse_target(pred, meta):
    scaler=meta["scaler_y"]; scale=float(scaler["scale"][0]); offset=float(scaler["min"][0])
    if not np.isfinite([scale,offset]).all() or scale<=0: raise ValueError("Scaler target tidak valid")
    return (np.asarray(pred,dtype=np.float64)-offset)/scale

def verify_model(root, name, lock):
    if name not in MODELS: raise ValueError("Model tidak dikenali")
    path=Path(root)/"models"/name
    cfg=read_json(path/"model_config.json")
    if cfg!=lock["Models"][name]["Config"]:
        raise ValueError(f"Konfigurasi {name} tidak sesuai eksperimen terkunci.")
    if sha256(path/"model.weights.h5")!=lock["Models"][name]["Weights_SHA256"]:
        raise ValueError(f"Bobot {name} tidak sesuai eksperimen terkunci.")
    expected=[WINDOW,32 if name.startswith("VMD-") else 25]
    if list(cfg["input_shape"])!=expected or int(cfg["output_size"])!=4:
        raise ValueError(f"Dimensi {name} tidak cocok.")
    return path,cfg

def import_sources(root, need_vmd):
    # Only import code from the researcher's local, verified export.
    folder=(Path(root)/"source").resolve()
    names=["lstm_cell.py","model_lstm.py","model_bilstm.py"] + (["vmd_scratch.py"] if need_vmd else [])
    manifest=read_json(Path(root)/"source_sha256.json")
    for n in names:
        if sha256(folder/n)!=manifest[n]: raise ValueError(f"Source {n} berbeda dari ekspor.")
    sys.path.insert(0,str(folder))
    try:
        for n in names:
            key=n[:-3]
            old=sys.modules.get(key)
            if old and Path(getattr(old,"__file__","")).resolve()!=folder/n:
                raise RuntimeError("Source model lain telah dimuat. Restart Streamlit.")
        from model_lstm import build_lstm
        from model_bilstm import build_bilstm
        if need_vmd:
            from vmd_scratch import vmd_batch
        else: vmd_batch=None
        return build_lstm,build_bilstm,vmd_batch
    finally: sys.path.remove(str(folder))

def fuse(x, meta, vm, vmd_batch):
    idx=meta["fitur_full_model"].index(meta["target_model"])
    modes, _, _, _, converged=vmd_batch(x[:,:,idx].astype(np.float64),**vm["config"])
    out=np.concatenate([modes.transpose(0,2,1).astype(np.float32),np.delete(x,idx,axis=2)],axis=-1)
    if out.shape!=(len(x),WINDOW,32) or not np.isfinite(out).all():
        raise ValueError("Hasil VMD / feature fusion tidak valid.")
    if not np.asarray(converged,dtype=bool).all():
        raise ValueError("VMD tidak konvergen untuk jendela ini; pilih waktu lain.")
    return out

def predict(root, x, when, models):
    import tensorflow as tf
    root=Path(root)
    meta,lock,vmd=read_contract(root)
    if not models or any(m not in MODELS for m in models): raise ValueError("Pilih model yang valid.")
    if x.shape!=(1,48,25) or not np.isfinite(x).all(): raise ValueError("Input inferensi tidak valid.")
    needs=any(m.startswith("VMD-") for m in models)
    lstm,bilstm,vmd_batch=import_sources(root,needs)
    fused=fuse(x,meta,vmd,vmd_batch) if needs else None
    rows=[]
    for name in models:
        path,cfg=verify_model(root,name,lock)
        tf.keras.backend.clear_session()
        b=bilstm if name.endswith("BiLSTM") else lstm
        model=b(input_shape=tuple(cfg["input_shape"]),output_size=int(cfg["output_size"]),
                units=int(cfg["units"]),dropout_rate=float(cfg["dropout_rate"]),
                learning_rate=float(cfg["learning_rate"]))
        model.load_weights(str(path/"model.weights.h5"))
        pred=inverse_target(model.predict(fused if name.startswith("VMD-") else x,
                           batch_size=int(cfg["batch_size"]),verbose=0),meta)
        if pred.shape!=(1,4) or not np.isfinite(pred).all(): raise ValueError("Output model tidak valid.")
        for h,p in zip(HORIZONS,pred[0]):
            rows.append({"Model":name,"Waktu_Prediksi":when,"Waktu_Target":when+pd.Timedelta(minutes=h),
                         "Horizon_menit":h,"Prediksi_kt":float(p)})
        del model
    return pd.DataFrame(rows)
