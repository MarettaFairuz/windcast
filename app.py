"""WindCast 4.2 — antarmuka publik dan ruang penelitian.
Gunakan bersama engine.py dan artifacts/ dari eksperimen final.
Waktu arsip mengikuti dataset asli; tidak dianggap real-time.
"""
from pathlib import Path
from io import BytesIO
from html import escape
import hashlib
import math
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from engine import MODELS, HORIZONS, read_contract, read_json, ready_windows, make_window, predict

ROOT = Path(__file__).resolve().parent
A, R = ROOT / "artifacts", ROOT / "artifacts" / "results"
st.set_page_config(page_title="WindCast | Prediksi Kecepatan Angin Jangka Pendek", page_icon="🌬️", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
.stApp {background:#edf5fa;color:#17364a}
[data-testid="stAppViewContainer"] {background:linear-gradient(140deg,#eef8fc 0%,#f8fbfd 50%,#eaf3fa 100%)}
.block-container {max-width:1280px;padding-top:2.2rem;padding-bottom:3rem}
h1,h2,h3 {font-family:Manrope,system-ui,sans-serif!important;letter-spacing:-.035em;color:#10354d}
[data-testid="stMarkdownContainer"] p {line-height:1.53}
[data-testid="stSidebar"] {background:linear-gradient(165deg,#0b2947 0%,#113f58 58%,#075f68 100%);}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding:1.6rem 1.1rem}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {color:#c9e6ef}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 {color:#fff!important}
[data-testid="stSidebar"] [data-testid="stButton"] button {
  width:100%; min-height:48px; border-radius:10px; justify-content:flex-start;
  padding:.65rem .9rem; border:1px solid transparent; color:#ecfaff!important;
  background:transparent; font-weight:600; box-shadow:none;
}
[data-testid="stSidebar"] [data-testid="stButton"] button p {color:#ecfaff!important;font-size:.96rem;font-weight:650}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {background:#ffffff16;border-color:#ffffff25}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {
  background:#18a9ac35;border-color:#65e4df55;color:#fff!important
}
[data-testid="stSidebar"] [data-testid="stButton"] button:focus-visible {outline:2px solid #b9fff3}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:#b4d9e4!important}
[data-testid="stSidebar"] hr {border-color:#ffffff35}
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {color:#fff}
.wc-brand{display:flex;align-items:center;gap:11px;margin-bottom:1.4rem}
.wc-logo {background:#14b8a6;border-radius:13px;width:44px;height:44px;display:grid;place-items:center;font-size:25px;color:white;box-shadow:0 3px 18px #00c4ba39}
.wc-brand b{font-family:Manrope,system-ui,sans-serif;color:#fff;font-size:1.45rem;letter-spacing:-.04em}
.wc-brand small{display:block;color:#a9d4e3;font-size:.72rem;letter-spacing:.04em}
.wc-zone{margin-top:.3rem;padding:12px 13px;border:1px solid #ffffff26;border-radius:11px;background:#ffffff0c;color:#c9e6ef}
.wc-zone-title{color:#ecf9fc;font-size:12px;font-weight:700;margin-bottom:9px;letter-spacing:.015em}
.wc-zone-row{display:grid;grid-template-columns:39px 1fr;align-items:baseline;gap:7px;font-size:11px;line-height:1.45}
.wc-zone-row+.wc-zone-row{margin-top:5px}
.wc-zone-row b{color:#d6f8f5;font-size:11px;font-weight:700}

.wc-hero {position:relative;overflow:hidden;border-radius:24px;padding:30px 34px;background:linear-gradient(112deg,#0c3055 0%,#075c76 64%,#0e9b9b 100%);color:#fff;box-shadow:0 12px 34px #16577b22}
.wc-hero-inner{position:relative;z-index:1}
.wc-location{font-size:13px;color:#c5f4f4;font-weight:600;letter-spacing:.04em}
.wc-hero h2 {font-family:Manrope,system-ui,sans-serif!important;color:#fff!important;font-size:clamp(25px,2.7vw,38px);line-height:1.2;margin:.5rem 0 .6rem;max-width:680px;padding:0}
.wc-hero p{color:#cbeef5;margin:0;max-width:650px;font-size:14px}
.wc-hero-metrics{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:24px}
.wc-hero-stat {min-width:0;padding:17px 20px;background:#ffffff13;border:1px solid #ffffff26;border-radius:16px}
.wc-hero-stat label{color:#c5edef;font-size:12px;display:block;font-weight:600;margin-bottom:5px}
.wc-hero-stat strong{font-size:clamp(21px,3vw,38px);font-weight:800;line-height:1.2;color:#fff;display:inline-block;letter-spacing:-.05em;overflow-wrap:anywhere}
.wc-hero-stat small{color:#c5edef;font-size:12px;display:block;margin-top:4px}
.wc-hero-stat strong.wc-sm{font-size:clamp(16px,2.1vw,25px)}
.wc-hero-stat .wc-compass{font-size:13px;color:#e5f8fa;font-weight:650;margin-top:5px}
.wc-forecast-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:4px 0 18px}
.wc-card{background:#fff;border:1px solid #d9e9ef;border-radius:17px;padding:18px 17px;min-width:0;box-shadow:0 6px 15px #1b4a6410;border-top:3px solid var(--accent)}
.wc-card .wc-time{color:#54788c;font-size:12px;font-weight:600}
.wc-card .wc-hour{color:#12384f;font-size:19px;font-weight:700;margin:4px 0 12px}
.wc-card .wc-value{font-family:Manrope,system-ui,sans-serif;color:#103a57;font-size:clamp(24px,2.9vw,34px);font-weight:800;letter-spacing:-.06em;line-height:1}
.wc-card .wc-unit{font-size:13px;color:#537789;margin-left:4px;letter-spacing:0;font-weight:500}
.wc-pill{display:inline-flex;align-items:center;border-radius:30px;padding:5px 10px;font-size:12px;font-weight:700;margin-top:12px;white-space:nowrap;background:var(--bg);color:var(--fg)}
.wc-pill:before{content:"";background:currentColor;width:7px;height:7px;border-radius:100%;margin-right:6px}
.wc-callout{background:#d9eef2;color:#215a65;border:1px solid #c9e6e8;border-radius:12px;padding:12px 16px;font-size:13px;margin:8px 0 14px}
.wc-rule{border-left:4px solid var(--accent);border-radius:12px;background:white;padding:14px 18px;margin:6px 0 12px;color:#24495b}
.wc-rule b{display:block;color:var(--accent);font-size:17px;margin-bottom:5px}
.wc-rule .wc-recommend{margin-top:.65rem;border-top:1px solid #e5edf1;padding-top:.65rem;font-size:.95rem;line-height:1.5}
.wc-rule .wc-recommend strong{color:var(--accent)}
[data-testid="stRadio"] [role="radiogroup"]{flex-wrap:wrap!important;gap:.35rem 1rem!important}
[data-testid="stMetric"] {background:#fff;border:1px solid #dceaf0;border-radius:16px;padding:18px}
[data-testid="stMetricValue"] {color:#0b677b}
[data-testid="stVerticalBlockBorderWrapper"] {background:#fff;border-radius:16px}
[data-testid="stDataFrame"] {border-radius:13px;overflow:hidden}
.stButton button[kind="primary"] {background:#087e90;border-color:#087e90;color:white;font-weight:700;border-radius:10px}
@media(max-width:800px){.wc-hero{padding:24px}.wc-hero-metrics{grid-template-columns:1fr 1fr}.wc-forecast-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.block-container{padding-top:1.5rem}}
@media(max-width:440px){.wc-hero{padding:18px}.wc-hero-metrics{grid-template-columns:1fr}.wc-hero-stat{padding:12px}.wc-forecast-grid{gap:8px}.wc-card{padding:13px}.wc-pill{font-size:10px;padding:4px 8px}}
</style>""", unsafe_allow_html=True)

MONTHS = ("","Januari","Februari","Maret","April","Mei","Juni","Juli","Agustus","September","Oktober","November","Desember")

# Internal timestamps and model/CSV inputs are UTC. Only presentation uses WIB.
WIB_OFFSET = pd.Timedelta(hours=7)

def wib_time(value):
    t = pd.Timestamp(value)
    if pd.isna(t): return t
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t + WIB_OFFSET

def wib_series(values):
    return pd.to_datetime(values, errors="coerce", utc=True).dt.tz_localize(None) + WIB_OFFSET

def fmt_date(value, with_time=True):
    t = wib_time(value)
    if pd.isna(t): return "Tidak tersedia"
    return f"{t.day} {MONTHS[t.month]} {t.year}" + (f", {t:%H:%M} WIB" if with_time else "")

def fmt_wib(value):
    t = wib_time(value)
    return "—" if pd.isna(t) else f"{t:%H:%M} WIB"

def daily_time_slots(day):
    """All 48 half-hour clock slots in WIB, represented internally as UTC."""
    return list(pd.date_range(pd.Timestamp(day)-WIB_OFFSET,periods=48,freq="30min"))

def default_time_slot(slots, available):
    available=set(available)
    return max((i for i,t in enumerate(slots) if t in available),default=0)

def fmt_utc_note(value):
    t = pd.Timestamp(value)
    if pd.isna(t): return ""
    if wib_time(t).date() != t.date():
        return f"({t:%d/%m/%Y %H:%M} UTC)"
    return f"({t:%H:%M} UTC)"

def wib_table(frame):
    out=frame.copy()
    columns={"timestamp":"Waktu (WIB)","Waktu_Prediksi":"Waktu pengamatan (WIB)",
             "Waktu_Target":"Waktu prediksi (WIB)","tersedia_sejak":"Tersedia sejak (WIB)"}
    for old,new in columns.items():
        if old in out:
            out[old]=wib_series(out[old])
            out=out.rename(columns={old:new})
    return out

def fmt_num(value, digits=1):
    return f"{float(value):,.{digits}f}".replace(",", "@").replace(".", ",").replace("@", ".") if pd.notna(value) and np.isfinite(float(value)) else "—"


def interpretation(message):
    """Render data-derived commentary directly below the corresponding result."""
    if message:
        st.markdown(f'<div class="wc-callout"><strong>Interpretasi</strong><br>{escape(str(message))}</div>',unsafe_allow_html=True)

def finite_values(values):
    return pd.to_numeric(values,errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()

def forecast_interpretation(frame, observed=None):
    if frame is None or frame.empty:return
    f=frame.copy()
    f["Prediksi_kt"]=pd.to_numeric(f.Prediksi_kt,errors="coerce").replace([np.inf,-np.inf],np.nan)
    f=f.dropna(subset=["Prediksi_kt"]).sort_values("Horizon_menit").reset_index(drop=True)
    if f.empty:return
    if f.Model.nunique()>1:
        spread=f.groupby("Horizon_menit").Prediksi_kt.agg(["min","max"])
        spread["selisih"]=spread["max"]-spread["min"]
        h=spread.selisih.idxmax()
        interpretation(f"Perbedaan prediksi antar model terbesar pada {h} menit, yaitu {fmt_num(spread.loc[h,'selisih'],2)} knot.")
        return
    v=f.Prediksi_kt
    last=f.iloc[-1]
    time=fmt_wib(last.Waktu_Target)
    if len(v)==1:
        msg=f"Kecepatan angin diperkirakan {fmt_num(v.iloc[-1],2)} knot pada {time}."
    elif v.max()-v.min()<.01:
        msg=f"Kecepatan angin diperkirakan relatif stabil di sekitar {fmt_num(v.iloc[-1],2)} knot hingga {time}."
    elif np.all(np.diff(v)<=0):
        msg=f"Kecepatan angin diperkirakan menurun hingga {fmt_num(v.iloc[-1],2)} knot pada {time}."
    elif np.all(np.diff(v)>=0):
        msg=f"Kecepatan angin diperkirakan meningkat hingga {fmt_num(v.iloc[-1],2)} knot pada {time}."
    else:
        hi=f.loc[v.idxmax()]
        msg=f"Kecepatan angin diperkirakan berfluktuasi, dengan nilai tertinggi {fmt_num(hi.Prediksi_kt,2)} knot pada {fmt_wib(hi.Waktu_Target)}."
    if len(v)>1:
        msg+=f" Selama periode prediksi, kecepatannya berkisar antara {fmt_num(v.min(),2)} dan {fmt_num(v.max(),2)} knot. "
        if observed is not None and pd.notna(observed):
            delta=float(v.iloc[-1])-float(observed)
            msg+=f"Dibandingkan pengamatan acuan ({fmt_num(observed,2)} knot), nilai akhir diperkirakan {'lebih tinggi' if delta>0 else 'lebih rendah' if delta<0 else 'sama'} dengan selisih {fmt_num(abs(delta),2)} knot."
        else:msg+="Nilai ini merupakan keluaran model untuk waktu target, bukan pengamatan aktual."
    interpretation(msg)

def actual_interpretation(frame):
    if frame is None or frame.empty or not {"Aktual_kt","Prediksi_kt"}.issubset(frame):return
    results=[]
    groups=frame.groupby("Model",sort=False) if "Model" in frame else [("",frame)]
    for name,f in groups:
        pair=f[["Aktual_kt","Prediksi_kt"]].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
        if not pair.empty:
            results.append((name,len(pair),(pair.Prediksi_kt-pair.Aktual_kt).abs().mean(),len(f)))
    if not results:return
    if len(results)>1:
        errors=[r[2] for r in results]
        interpretation(f"MAE antar model berkisar {fmt_num(min(errors),2)}–{fmt_num(max(errors),2)} knot berdasarkan pasangan data aktual yang tersedia.")
    else:
        name,n,mae,total=results[0]
        prefix=f"{name}: " if "Model" in frame and frame.Model.nunique()>1 else ""
        msg=f"{prefix}Rata-rata selisih absolut prediksi terhadap pengamatan adalah {fmt_num(mae,2)} knot."
        if n<total:msg+=f" Dihitung dari {n:,} pasangan data yang tersedia."
        msg+=" MAE menggambarkan besarnya kesalahan dalam satuan knot, tanpa memperhitungkan arah kesalahan. Semakin kecil nilainya, semakin dekat hasil prediksi terhadap pengamatan pada data yang dibandingkan."
        interpretation(msg)

def series_interpretation(series, label="Kecepatan angin"):
    if isinstance(series,pd.DataFrame):series=series.iloc[:,0]
    v=finite_values(series)
    if v.empty:return
    interpretation(f"{label} mencapai {fmt_num(v.max(),2)} knot pada {fmt_date(v.idxmax())}, dengan rata-rata {fmt_num(v.mean(),2)} knot. Nilai terendah pada periode ini adalah {fmt_num(v.min(),2)} knot. Rentang tersebut menunjukkan variasi kecepatan angin selama interval yang ditampilkan.")

def dated_metrics(metrics,predictions):
    """Dates reflect actual paired targets used for each metric, in WIB."""
    out=metrics.copy()
    if "Tanggal target (WIB)" in out:out=out.drop(columns=["Tanggal target (WIB)"])
    spans={}
    if predictions is not None and not predictions.empty:
        f=predictions.copy()
        f["Waktu_Target"]=pd.to_datetime(f["Waktu_Target"],errors="coerce",utc=True)
        for col in ("Aktual_kt","Prediksi_kt"):
            f[col]=pd.to_numeric(f[col],errors="coerce").replace([np.inf,-np.inf],np.nan)
        f=f.dropna(subset=["Waktu_Target","Aktual_kt","Prediksi_kt"])
        keys=["Periode","Horizon_menit"]+(["Model"] if "Model" in out and "Model" in f else [])
        for key,g in f.groupby(keys,sort=False):
            a,b=wib_time(g.Waktu_Target.min()),wib_time(g.Waktu_Target.max())
            spans[key]=a.strftime("%d/%m/%Y")+" – "+b.strftime("%d/%m/%Y")
    span=[]
    for _,r in out.iterrows():
        key=(r["Periode"],r["Horizon (menit)"] if "Horizon (menit)" in out else r["Horizon_menit"])
        if "Model" in out:key+=(r["Model"],)
        span.append(spans.get(key,"—"))
    out.insert(out.columns.get_loc("Periode")+1,"Tanggal target (WIB)",span)
    return out

def display_prediction_table(frame):
    """WIB target dates for the GUI; original observation date retained in download."""
    out=wib_table(frame).drop(columns=["Waktu pengamatan (WIB)"],errors="ignore")
    out=out.rename(columns={"Horizon_menit":"Jangka prediksi (menit)","Aktual_kt":"Aktual (knot)","Prediksi_kt":"Prediksi (knot)","Periode":"Dataset"})
    if "Dataset" in out:out["Dataset"]=out.Dataset.replace({"Testing":"Pengujian","Validation":"Validasi","Training":"Pelatihan"})
    if "Waktu prediksi (WIB)" in out:out["Waktu prediksi (WIB)"]=pd.to_datetime(out["Waktu prediksi (WIB)"],errors="coerce").dt.strftime("%d/%m/%Y %H:%M")
    cols=["Waktu prediksi (WIB)","Jangka prediksi (menit)","Aktual (knot)","Prediksi (knot)","Model","Dataset"]
    return out[[c for c in cols if c in out]]

def metric_interpretation(frame, metric="RMSE (knot)", horizon="Horizon (menit)", period="Periode"):
    if frame is None or frame.empty or metric not in frame or horizon not in frame:return
    groups=frame.groupby(period,sort=False) if period in frame else [("",frame)]
    messages=[]
    for label,g in groups:
        v=finite_values(g[metric])
        if v.empty:continue
        best=v.idxmax() if metric in ("R2","R²") else v.idxmin()
        unit="" if metric in ("R2","R²") else " knot"
        prefix=f"{label}: " if label else ""
        worst=v.idxmin() if metric in ("R2","R²") else v.idxmax()
        messages.append(f"{prefix}{metric.replace('R2','R²')} terbaik pada {g.loc[best,horizon]} menit ({fmt_num(v.loc[best],4)}{unit}) dan terlemah pada {g.loc[worst,horizon]} menit ({fmt_num(v.loc[worst],4)}{unit}).")
        if metric=="RMSE (knot)" and len(v)>1:
            ordered=g.assign(_v=pd.to_numeric(g[metric],errors="coerce")).dropna(subset=["_v"]).sort_values(horizon)
            if ordered._v.is_monotonic_increasing:messages.append("Kesalahan RMSE meningkat seiring bertambahnya jangka prediksi pada periode ini.")
            elif ordered._v.is_monotonic_decreasing:messages.append("Kesalahan RMSE menurun seiring bertambahnya jangka prediksi pada periode ini.")
            else:messages.append("Perubahan RMSE antarhorizon tidak membentuk tren monoton.")
    if messages:

        interpretation(" ".join(messages))

def loss_interpretation(history):
    if history is None or "val_loss" not in history:return
    vals=finite_values(history.val_loss)
    if vals.empty:return
    idx=vals.idxmin()
    epoch=history.loc[idx,"Epoch"] if "Epoch" in history else history.index.get_loc(idx)+1
    msg=f"Validation loss terendah tercapai pada epoch {epoch}, sebesar {fmt_num(vals.loc[idx],6)}. Validation loss berubah dari {fmt_num(vals.iloc[0],6)} pada awal pelatihan menjadi {fmt_num(vals.iloc[-1],6)} pada epoch terakhir."
    if "loss" in history:
        train=finite_values(history.loss)
        if not train.empty:msg+=f" Training loss berubah dari {fmt_num(train.iloc[0],6)} menjadi {fmt_num(train.iloc[-1],6)}."
    interpretation(msg)

def ga_interpretation(frame, column):
    if frame is None or column not in frame:return
    f=frame.sort_values("Generasi") if "Generasi" in frame else frame
    v=finite_values(f[column])
    if v.empty:return
    idx=v.idxmin()
    gen=f.loc[idx,"Generasi"] if "Generasi" in f else f.index.get_loc(idx)+1
    interpretation(f"RMSE validasi terbaik selama optimasi adalah {fmt_num(v.loc[idx],4)} knot pada generasi {gen}. Nilai RMSE validasi pada generasi awal adalah {fmt_num(v.iloc[0],4)} knot dan pada generasi terakhir adalah {fmt_num(v.iloc[-1],4)} knot.")

def category(value):
    if not pd.notna(value) or not np.isfinite(float(value)) or float(value) < 0:
        return ("Tidak tersedia", "#64748b", "#eef2f7")
    if value < 15: return ("Normal", "#10806a", "#dcf7ec")
    if value < 25: return ("Perlu perhatian", "#9b6108", "#fff0cc")
    return ("Tinggi", "#bb3546", "#ffe6e9")

def pill(value):
    name, fg, bg = category(value)
    return f'<span class="wc-pill" style="--fg:{fg};--bg:{bg}">{escape(name)}</span>'

@st.cache_data(show_spinner=False, max_entries=32)
def _read_csv(path, mtime):
    return pd.read_csv(path)

def csv_file(path, quiet=False):
    path = Path(path)
    if not path.is_file():
        if not quiet:
            st.info("Data untuk bagian ini belum tersedia. Hasil lainnya tetap dapat dibuka.")
        return None
    return _read_csv(str(path), path.stat().st_mtime_ns).copy()

def json_file(path):
    try:
        return read_json(path)
    except (OSError, ValueError):
        return None

def download(df, name, key):
    st.download_button("Unduh data (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                       name, "text/csv", key=key)

def locked_model():
    lock = json_file(R / "locked_experiment.json")
    model = lock.get("Selected_Model") if lock else None
    return model if model in MODELS else None

def forecast_frame(model):
    if not model: return None
    frame = csv_file(R / "forecasting_seluruh_model.csv", quiet=True)
    if frame is None: return None
    df = frame.loc[frame.Model == model].copy()
    for c in ("Waktu_Prediksi", "Waktu_Target"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df = df.dropna(subset=["Waktu_Prediksi","Waktu_Target","Prediksi_kt"]).sort_values("Horizon_menit")
    if len(df) != 4 or set(df.Horizon_menit) != set(HORIZONS) or df.Waktu_Prediksi.nunique() != 1:
        return None
    return df

def data_file(split="test"):
    df = csv_file(A / "data" / f"{split}_scaled.csv", quiet=True)
    if df is None: return None
    df["timestamp"] = pd.to_datetime(df.timestamp, errors="coerce")
    return df.dropna(subset=["timestamp"]).sort_values("timestamp")

def get_observation(df, origin):
    if df is None or "target_aktual_kt" not in df: return None
    sub = df[(df.timestamp <= origin) & df.target_aktual_kt.notna()]
    if sub.empty: return None
    return sub.iloc[-1]

def direction(row):
    if row is None or row.get("arah_missing", 1) == 1: return ("—", "Arah tidak tersedia")
    if row.get("arah_tenang", 0) == 1: return ("Tenang", "Tidak ada arah tetap")
    if row.get("arah_variabel", 0) == 1: return ("Bervariasi", "Arah tidak tetap")
    s, c = row.get("arah_sin", np.nan), row.get("arah_cos", np.nan)
    if not np.isfinite([s,c]).all() or math.hypot(s,c) < 0.5: return ("—", "Arah tidak tersedia")
    angle = round(math.degrees(math.atan2(s, c))) % 360
    # Delapan sektor mata angin mengikuti klasifikasi pada data METAR penelitian.
    compass = ["Utara","Timur Laut","Timur","Tenggara","Selatan","Barat Daya","Barat","Barat Laut"][int((angle+22.5)//45)%8]
    return (f"{angle}°", compass)

def gust(row):
    if row is None: return "—"
    if row.get("gust_terdeteksi", 0) != 1: return "Tidak tercatat"
    meta = json_file(A / "metadata_preprocessing.json")
    if not meta: return "—"
    try:
        idx = meta["fitur_diskalakan"].index("gust_kt")
        v = float(row["gust_kt"])*meta["scaler_X"]["scale"][idx]+meta["scaler_X"]["mean"][idx]
        return fmt_num(v, 0)+" kt"
    except (KeyError, IndexError, ValueError, TypeError): return "—"

def forecast_cards(df):
    if df is None or df.empty:
        st.info("Prakiraan dari arsip belum tersedia.")
        return
    cards = []
    for _, r in df.sort_values("Horizon_menit").iterrows():
        _, fg, _ = category(r.Prediksi_kt)
        cards.append(f'<div class="wc-card" style="--accent:{fg}"><div class="wc-time">+{int(r.Horizon_menit)} menit</div><div class="wc-hour">{escape(fmt_wib(r.Waktu_Target))}</div><div class="wc-time">{wib_time(r.Waktu_Target):%d/%m/%Y} · {escape(fmt_utc_note(r.Waktu_Target))}</div><div class="wc-value">{fmt_num(r.Prediksi_kt,2)}<span class="wc-unit">knot</span></div>{pill(r.Prediksi_kt)}</div>')
    st.markdown('<div class="wc-forecast-grid">'+"".join(cards)+"</div>", unsafe_allow_html=True)

def forecast_table(df, key):
    if df is None or df.empty: return
    df = df.copy().sort_values(["Model","Horizon_menit"])
    df["Kondisi"] = df.Prediksi_kt.map(lambda x: category(x)[0])
    columns = {"Model":"Model", "Waktu_Prediksi":"Waktu pengamatan (WIB)", "Waktu_Target":"Waktu prediksi (WIB)",
               "Horizon_menit":"Menit ke depan", "Prediksi_kt":"Prediksi (knot)", "Kondisi":"Kondisi"}
    if "Aktual_kt" in df:
        columns["Aktual_kt"] = "Pengamatan aktual (knot)"
    for tcol in ("Waktu_Prediksi","Waktu_Target"):
        df[tcol]=wib_series(df[tcol])
    table = df[list(columns)].rename(columns=columns)
    display = table.drop(columns=["Waktu pengamatan (WIB)"]).copy()
    actual_col = "Pengamatan aktual (knot)"
    if actual_col in display:
        missing = display[actual_col].isna().any()
        display[actual_col] = display[actual_col].map(lambda v: fmt_num(v,2) if pd.notna(v) else "—")
    else:
        missing = False
    st.dataframe(display, hide_index=True, use_container_width=True,
                 column_config={"Prediksi (knot)":st.column_config.NumberColumn(format="%.2f")})
    if missing:
        st.caption("Tanda (—) berarti data pengamatan aktual belum tersedia.")
    download(table, "prakiraan_angin.csv", key)

OBS_COLOR = "#2563B5"
PRED_COLOR = "#D97706"

def utc_line_chart(frame, x_title, y_title, colors=None):
    """Use shifted display coordinates with a UTC scale so browser zone cannot shift WIB twice."""
    data = frame.copy()
    series = list(data.columns)
    data.insert(0, "Waktu", (pd.to_datetime(data.index, utc=True)+WIB_OFFSET).strftime("%Y-%m-%dT%H:%M:%SZ"))
    data = data.melt(id_vars="Waktu", var_name="Seri", value_name="Kecepatan")
    data["Waktu_WIB"] = data["Waktu"].str.replace("T"," ",regex=False).str.replace("Z"," WIB",regex=False)
    scale = alt.Scale(domain=series, range=colors) if colors and len(colors)==len(series) else alt.Scale(domain=series)
    alt.data_transformers.disable_max_rows()
    chart = alt.Chart(data).mark_line().encode(
        x=alt.X("Waktu:T", title=x_title, scale=alt.Scale(type="utc"), axis=alt.Axis(format="%d %b %H:%M", labelOverlap=True)),
        y=alt.Y("Kecepatan:Q", title=y_title, scale=alt.Scale(zero=True)),
        color=alt.Color("Seri:N", scale=scale, legend=alt.Legend(title=None, orient="bottom") if len(series)>1 else None),
        tooltip=[alt.Tooltip("Waktu_WIB:N", title="Waktu (WIB)"),"Seri:N",alt.Tooltip("Kecepatan:Q", format=".2f")],
    )
    if "Prakiraan" in series:
        chart = chart.encode(strokeDash=alt.StrokeDash("Seri:N", scale=alt.Scale(domain=series, range=[[7,4] if name=="Prakiraan" else [1,0] for name in series]), legend=alt.Legend(title=None, orient="bottom") if len(series)>1 else None))
    st.altair_chart(chart, use_container_width=True)

def plot_forecast(df, historical=None, origin=None):
    if df is None or df.empty: return
    f = df.copy()
    f["Waktu_Target"] = pd.to_datetime(f.Waktu_Target)
    p = f.pivot(index="Waktu_Target", columns="Model", values="Prediksi_kt").sort_index()
    if len(p.columns)==1: p.columns=["Prakiraan"]
    if historical is not None and origin is not None and "target_aktual_kt" in historical:
        known = historical.loc[(historical.timestamp>=origin-pd.Timedelta(hours=24))&(historical.timestamp<=origin),
                               ["timestamp","target_aktual_kt"]].set_index("timestamp").rename(columns={"target_aktual_kt":"Pengamatan"})
        p = known.join(p,how="outer").sort_index()
        if "Prakiraan" in p and origin in known.index and pd.notna(known.loc[origin,"Pengamatan"]):
            p.loc[origin,"Prakiraan"] = known.loc[origin,"Pengamatan"]
        utc_line_chart(p, "Waktu pengamatan / prediksi (WIB)", "Kecepatan angin (knot)", [OBS_COLOR,PRED_COLOR] if len(p.columns)==2 else None)
    else:
        utc_line_chart(p, "Waktu prediksi (WIB)", "Kecepatan angin (knot)", [PRED_COLOR] if len(p.columns)==1 else None)

def hero(row, origin):
    speed = row.get("target_aktual_kt", np.nan) if row is not None else np.nan
    date = fmt_date(row.timestamp) if row is not None else "Belum tersedia"
    speed_text = fmt_num(speed, 0) if pd.notna(speed) else "—"
    observed_at = row.timestamp if row is not None else pd.NaT
    hour = fmt_wib(observed_at)
    date = fmt_date(observed_at, with_time=False)
    st.markdown(f'''<div class="wc-hero"><div class="wc-hero-inner">
      <div class="wc-location">Bandara Internasional Juanda · WARR</div>
      <h2>Prediksi Kecepatan Angin Jangka Pendek</h2>
      <p>Perkiraan kecepatan angin hingga 120 menit ke depan.</p>
      <div class="wc-hero-metrics">
        <div class="wc-hero-stat"><label>Kecepatan angin teramati</label><strong>{escape(speed_text)}</strong> &nbsp;knot<small>Pengamatan terakhir</small></div>
        <div class="wc-hero-stat"><label>Waktu pengamatan</label><strong class="wc-sm">{escape(hour)}</strong><small>{escape(date)}</small><small>{escape(fmt_utc_note(observed_at))}</small></div>
      </div></div></div>''', unsafe_allow_html=True)

def home():
    model = locked_model()
    f = forecast_frame(model)
    data = data_file()
    origin = pd.Timestamp(f.Waktu_Prediksi.iloc[0]) if f is not None else (data.timestamp.max() if data is not None and not data.empty else None)
    row = get_observation(data, origin) if origin is not None else None
    hero(row, origin)
    st.markdown("### Prakiraan kecepatan angin")
    if f is not None:
        st.caption(f"Prediksi berdasarkan pengamatan {fmt_date(origin)} · Model {model} · Satuan knot")
        forecast_cards(f)
        with st.container(border=True):
            st.subheader("Tren kecepatan angin")
            plot_forecast(f, data, origin)
            forecast_interpretation(f, row.get("target_aktual_kt") if row is not None else None)
    else:
        st.info("Prakiraan belum bisa ditampilkan. Data hasil penelitian sedang disiapkan.")
    st.caption("Sumber data: METAR Juanda (OGIMET).")

@st.cache_data(show_spinner=False, max_entries=5)
def prepare_data(blob, meta):
    return ready_windows(pd.read_csv(BytesIO(blob)),meta)

def units_label(model):
    return "BiLSTM units (per arah)" if model.endswith("BiLSTM") else "LSTM units"

def model_parameter_table(cfg, model):
    rows=[]
    for name,key in [(units_label(model),"units"),("Learning rate","learning_rate"),("Dropout","dropout_rate"),
                     ("Batch size","batch_size"),("Epochs maksimum","epochs"),("Patience","patience"),("Seed","seed")]:
        value=cfg.get(key,cfg.get(key.capitalize()))
        if value is not None:
            rows.append({"Hyperparameter":name,"Nilai":str(value)})
    return pd.DataFrame(rows)

def experimental_windows(df,x,valid,meta,limit,split=(70,15,15)):
    """Chronological, nonoverlapping partitions. Use only real target measurements."""
    if "target_aktual_kt" not in df:
        raise ValueError("Pelatihan membutuhkan kolom target_aktual_kt (kecepatan aktual dalam knot).")
    actual=pd.to_numeric(df.target_aktual_kt,errors="coerce").to_numpy(dtype=float)
    ts=df.timestamp.to_numpy(dtype="datetime64[ns]")
    available=df.tersedia_sejak.to_numpy(dtype="datetime64[ns]")
    bounds=split_boundaries(len(df),split)
    # Training/validation/testing use disjoint source observations, including all 48 inputs and 4 targets.
    scale=float(meta["scaler_y"]["scale"][0]); offset=float(meta["scaler_y"]["min"][0])
    result=[]
    for part,(start,end) in enumerate(zip(bounds[:-1],bounds[1:])):
        candidates=[]
        for i in valid:
            if i-47<start or i+4>=end: continue
            target=actual[i+1:i+5]
            if (len(target)==4 and np.isfinite(target).all() and (target>=0).all()
                and np.all(np.diff(ts[i:i+5])==np.timedelta64(30,"m"))
                and not np.isnat(available[i+1:i+5]).any()
                and np.all(available[i+1:i+5]<=ts[end-1])):
                candidates.append(i)
        nmax=limit if part==0 else max(64,limit//4)
        if len(candidates)>nmax:
            candidates=[candidates[j] for j in np.linspace(0,len(candidates)-1,nmax,dtype=int)]
        if len(candidates)<20:
            raise ValueError("Data terlalu sedikit untuk tiga bagian kronologis; diperlukan minimal 20 sekuens valid per bagian.")
        X=np.stack([x[i-47:i+1] for i in candidates]).astype(np.float32)
        Y=np.stack([actual[i+1:i+5] for i in candidates])
        result.append((X,(Y*scale+offset).astype(np.float32),np.array(candidates,dtype=int),Y))
    return result

def experimental_vmd(part,meta,vm,vmd_batch):
    X,Y,idx,actual=part
    j=meta["fitur_full_model"].index(meta["target_model"])
    out=[]; masks=[]
    # Batch kecil membatasi kebutuhan memori. Hanya jendela konvergen dipakai.
    for start in range(0,len(X),32):
        b=X[start:start+32]
        modes, _, _, _, conv=vmd_batch(b[:,:,j].astype(np.float64),**vm["config"])
        features=np.concatenate([modes.transpose(0,2,1).astype(np.float32),np.delete(b,j,axis=2)],axis=-1)
        good=np.asarray(conv,dtype=bool).reshape(-1) & np.isfinite(features).all(axis=(1,2))
        out.append(features[good]);masks.append(good)
    good=np.concatenate(masks)
    if good.sum()<20:
        raise ValueError("Jendela VMD yang konvergen kurang dari 20 pada salah satu bagian data.")
    return np.concatenate(out),Y[good],idx[good],actual[good]

def fit_experiment_scaling(df,x,meta,split):
    """Refit affine normalization solely from rows available within training.
    Input CSV uses the original research feature encoding and scale.
    Preprocessing upstream of the provided CSV is not repeated.
    """
    stop=split_boundaries(len(df),split)[1]
    if stop<1:raise ValueError("Data training kosong.")
    timestamp=pd.to_datetime(df.timestamp,utc=True)
    available=pd.to_datetime(df.tersedia_sejak,utc=True)
    mask=(available.iloc[:stop].notna() & (available.iloc[:stop]<=timestamp.iloc[stop-1])).to_numpy()
    mask &= pd.to_numeric(df.gap_panjang.iloc[:stop],errors="coerce").eq(0).to_numpy()
    indices=[meta["fitur_full_model"].index(c) for c in meta["fitur_diskalakan"]]
    values=np.asarray(x[:stop,indices],dtype=np.float64)
    valid=mask & np.isfinite(values).all(axis=1)
    if not valid.any():raise ValueError("Fitur training valid tidak tersedia untuk normalisasi.")
    mean=values[valid].mean(axis=0)
    std=values[valid].std(axis=0)
    std=np.where(std>0,std,1.)
    actual=pd.to_numeric(df.target_aktual_kt.iloc[:stop],errors="coerce").to_numpy(dtype=float)
    y=actual[mask & np.isfinite(actual) & (actual>=0)]
    if not len(y):raise ValueError("Target training valid tidak tersedia.")
    lo,hi=float(y.min()),float(y.max())
    scale=1./(hi-lo) if hi>lo else 1.
    return {"indices":indices,"mean":mean.tolist(),"std":std.tolist(),
            "target":{"method":"minmax","data_min":[lo],"data_max":[hi],"data_range":[hi-lo],"scale":[scale],"min":[-lo*scale]}}

def apply_experiment_scaling(x,scaler):
    if scaler is None:return x
    out=np.array(x,dtype=np.float32,copy=True)
    idx=scaler["indices"]
    out[...,idx]=(out[...,idx]-np.asarray(scaler["mean"]))/np.asarray(scaler["std"])
    return out

def run_manual_experiment(df,x,valid,meta,vm,preset,params,limit,progress_fn=None,ga=None,split=(70,15,15),refit=False):
    """Train on chronological experimental partitions, never overwrite research artifacts."""
    from engine import import_sources, inverse_target
    import tensorflow as tf
    scaler=fit_experiment_scaling(df,x,meta,split) if refit else None
    if scaler is not None:
        x=apply_experiment_scaling(x,scaler)
        meta={**meta,"scaler_y":scaler["target"]}
    parts=experimental_windows(df,x,valid,meta,limit,split=split)
    use_vmd=preset.startswith("VMD-")
    lstm,bilstm,vmd_batch=import_sources(A,use_vmd)
    if use_vmd:
        if progress_fn: progress_fn(0,"Menyiapkan fitur VMD…")
        parts=[experimental_vmd(part,meta,vm,vmd_batch) for part in parts]
    (Xtr,Ytr,_,_),(Xva,Yva,iva,ava),(Xte,Yte,ite,ate)=parts
    builder=bilstm if preset.endswith("BiLSTM") else lstm
    opts=tf.data.Options()
    opts.threading.private_threadpool_size=1
    opts.threading.max_intra_op_parallelism=1
    def dataset(X,Y,batch):
        return tf.data.Dataset.from_tensor_slices((X,Y)).batch(batch).with_options(opts)
    def fit(config,stage,start,span):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(int(config["seed"]))
        model=builder(input_shape=tuple(Xtr.shape[1:]),output_size=4,units=int(config["units"]),
                      dropout_rate=float(config["dropout_rate"]),learning_rate=float(config["learning_rate"]))
        class Progress(tf.keras.callbacks.Callback):
            def on_epoch_end(self,epoch,logs=None):
                if progress_fn:progress_fn(start+span*(epoch+1)/config["epochs"],f"{stage}: epoch {epoch+1}/{config['epochs']}")
        hist=model.fit(dataset(Xtr,Ytr,config["batch_size"]),
                       validation_data=dataset(Xva,Yva,config["batch_size"]),
                       epochs=int(config["epochs"]),shuffle=False,
                       callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=int(config["patience"]),restore_best_weights=True),Progress()],verbose=0)
        return model,hist
    def evaluate(model,X):
        # Batched direct forward passes avoid additional tf.data worker pools.
        result=inverse_target(np.concatenate([model(X[i:i+128],training=False).numpy() for i in range(0,len(X),128)]),meta)
        if result.shape!=(len(X),4) or not np.isfinite(result).all():
            raise ValueError("Output model tidak valid.")
        return result
    ga_history=[]
    final_params=dict(params)
    try:
        if ga:
            rng=np.random.default_rng(params["seed"])
            genes=("units","learning_rate","dropout_rate","batch_size")
            def random_gene(k):
                if k=="units": return int(rng.choice([32,64,96,128]))
                if k=="batch_size": return int(rng.choice([32,64,128]))
                if k=="learning_rate":return float(rng.uniform(.0001,.01))
                return float(rng.uniform(0,.5))
            pop=[{k:params[k] for k in genes}]+[{k:random_gene(k) for k in genes} for _ in range(ga["population"]-1)]
            cache={};best=None;best_score=float("inf");stale=0
            total=ga["population"]*ga["generations"]
            for generation in range(ga["generations"]):
                scores=[]
                for j,candidate in enumerate(pop):
                    token=tuple(candidate[k] for k in genes)
                    if token not in cache:
                        conf={**params,**candidate}
                        trained,_=fit(conf,f"GA generasi {generation+1}, kandidat {j+1}",.85*(generation*len(pop)+j)/total,.85/total)
                        # Only validation RMSE selects candidates. Test data is never used for GA.
                        score=float(np.sqrt(np.mean((evaluate(trained,Xva)-ava)**2,axis=0)).mean())
                        cache[token]=score
                        del trained
                    scores.append(cache[token])
                best_i=int(np.argmin(scores))
                current=float(scores[best_i])
                ga_history.append({"Generasi":generation+1,"RMSE validasi terbaik (knot)":current,"Kandidat dievaluasi (unik)":len(cache)})
                if current<best_score:
                    best_score=current;best=pop[best_i].copy();stale=0
                else:stale+=1
                if stale>=ga["patience"]:break
                def tournament():
                    ids=rng.choice(len(pop),size=min(ga["tournament"],len(pop)),replace=False)
                    return pop[min(ids,key=lambda i:scores[i])]
                children=[best.copy()]
                while len(children)<len(pop):
                    p1,p2=tournament(),tournament()
                    child=p1.copy()
                    if rng.random()<ga["crossover"]:
                        child={k:(p1[k] if rng.random()<.5 else p2[k]) for k in genes}
                    for k in genes:
                        if rng.random()<ga["mutation"]:child[k]=random_gene(k)
                    children.append(child)
                pop=children
            final_params.update(best)
        model,hist=fit(final_params,"Pelatihan model akhir eksperimen",.85 if ga else 0,.15 if ga else 1)
        label=preset+(" · GA baru" if ga else " · manual" if "GA-" not in preset else " · parameter manual (tanpa GA baru)")
        rows=[];metrics=[]
        for split,X,indices,actual in [("Validasi",Xva,iva,ava),("Pengujian",Xte,ite,ate)]:
            pred=evaluate(model,X)
            for j,h in enumerate(HORIZONS):
                errors=pred[:,j]-actual[:,j]
                ss=np.sum((actual[:,j]-actual[:,j].mean())**2)
                metrics.append({"Periode":split,"Horizon (menit)":h,"RMSE (knot)":float(np.sqrt(np.mean(errors**2))),
                                "MAE (knot)":float(np.mean(np.abs(errors))),
                                "R²":float(1-np.sum(errors**2)/ss) if ss>0 else np.nan})
                for k,i in enumerate(indices):
                    origin=df.timestamp.iloc[i]
                    rows.append({"Periode":split,"Model":label,"Waktu_Prediksi":origin,"Waktu_Target":origin+pd.Timedelta(minutes=h),
                                 "Horizon_menit":h,"Prediksi_kt":float(pred[k,j]),"Aktual_kt":float(actual[k,j])})
        weights=[w.copy() for w in model.get_weights()]
        return {"prediksi":pd.DataFrame(rows),"metrik":pd.DataFrame(metrics),"loss":pd.DataFrame(hist.history),
                "n":[len(Xtr),len(Xva),len(Xte)],"params":final_params,"preset":preset,"label":label,
                "weights":weights,"input_shape":tuple(Xtr.shape[1:]),"vmd":dict(vm["config"]) if use_vmd else None,
                "ga_history":pd.DataFrame(ga_history),"ga":ga,"experiment_scaler":scaler}
    finally:
        tf.keras.backend.clear_session()


def predict_experiment(result, x, when, meta):
    """Reconstruct session model using its own architecture, learned weights and VMD settings."""
    from engine import import_sources, inverse_target
    import tensorflow as tf
    scaler=result.get("experiment_scaler")
    if scaler is not None:
        x=apply_experiment_scaling(x,scaler)
        meta={**meta,"scaler_y":scaler["target"]}
    use_vmd=result["vmd"] is not None
    lstm,bilstm,vmd_batch=import_sources(A,use_vmd)
    if use_vmd:
        j=meta["fitur_full_model"].index(meta["target_model"])
        modes,_,_,_,conv=vmd_batch(x[:,:,j].astype(np.float64),**result["vmd"])
        if not np.asarray(conv,dtype=bool).all():raise ValueError("VMD tidak konvergen untuk waktu ini.")
        x=np.concatenate([modes.transpose(0,2,1).astype(np.float32),np.delete(x,j,axis=2)],axis=-1)
    if x.shape!=(1,*result["input_shape"]) or not np.isfinite(x).all():
        raise ValueError("Dimensi input model eksperimen tidak sesuai.")
    p=result["params"]
    try:
        tf.keras.backend.clear_session()
        builder=bilstm if result["preset"].endswith("BiLSTM") else lstm
        m=builder(input_shape=result["input_shape"],output_size=4,units=p["units"],dropout_rate=p["dropout_rate"],learning_rate=p["learning_rate"])
        m.set_weights(result["weights"])
        pred=inverse_target(m(x,training=False).numpy(),meta)
        if pred.shape!=(1,4) or not np.isfinite(pred).all():raise ValueError("Output prediksi tidak valid.")
        return pd.DataFrame([{"Model":result["label"],"Waktu_Prediksi":when,"Waktu_Target":when+pd.Timedelta(minutes=h),
                              "Horizon_menit":h,"Prediksi_kt":float(v)} for h,v in zip(HORIZONS,pred[0])])
    finally:tf.keras.backend.clear_session()


SPLIT_OPTIONS={"70 / 15 / 15":(70,15,15),"80 / 10 / 10":(80,10,10),"60 / 20 / 20":(60,20,20)}

def split_boundaries(n,split=(70,15,15)):
    percentages=tuple(map(int,split))
    if len(percentages)!=3 or sum(percentages)!=100 or min(percentages)<=0:
        raise ValueError("Proporsi data harus berjumlah 100% dan setiap bagian tidak boleh kosong.")
    return (0,n*percentages[0]//100,n*(percentages[0]+percentages[1])//100,n)

def partition_summary(df,split):
    bounds=split_boundaries(len(df),split)
    rows=[]
    for name,pct,lo,hi in zip(["Pelatihan","Validasi","Pengujian"],split,bounds[:-1],bounds[1:]):
        rows.append({"Bagian":name,"Proporsi (%)":pct,"Jumlah baris":hi-lo,
                     "Awal (WIB)":fmt_date(df.timestamp.iloc[lo]) if hi>lo else "—",
                     "Akhir (WIB)":fmt_date(df.timestamp.iloc[hi-1]) if hi>lo else "—"})
    return pd.DataFrame(rows)

def dataset_quality(raw,meta):
    stamps=pd.to_datetime(raw["timestamp"],errors="coerce",utc=True) if "timestamp" in raw else pd.Series(pd.NaT,index=raw.index,dtype="datetime64[ns, UTC]")
    actual=pd.to_numeric(raw["target_aktual_kt"],errors="coerce") if "target_aktual_kt" in raw else pd.Series(np.nan,index=raw.index)
    actual=actual.where(np.isfinite(actual)&(actual>=0))
    counts=pd.DataFrame({"Variabel":list(raw.columns),"Nilai kosong":raw.isna().sum().to_numpy()})
    counts["Kosong (%)"]=(counts["Nilai kosong"]*100/max(len(raw),1)).round(3)
    ordered=stamps.dropna().drop_duplicates().sort_values()
    irregular=int((ordered.diff().dropna()!=pd.Timedelta(minutes=30)).sum())
    required={"timestamp","tersedia_sejak","gap_panjang","target_aktual_kt",*meta["fitur_full_model"]}
    return stamps,actual,counts,irregular,sorted(required-set(raw.columns))

def confirm_dataset(source,blob,sample,meta,missing):
    with st.container(border=True):
        st.subheader("Konfigurasi data pemodelan")
        split_name=st.selectbox("Proporsi latih / validasi / uji (%)",list(SPLIT_OPTIONS),key="review_split_"+source,
                               format_func=lambda v:v+" — Konfigurasi penelitian" if v=="70 / 15 / 15" and source=="Data penelitian" else v)
        split=SPLIT_OPTIONS[split_name]
        refit=source!="Data penelitian" or split!=(70,15,15)
        st.caption("Pembagian kronologis tanpa jendela melintasi batas bagian.")
        if refit:
            st.caption("Normalisasi disesuaikan hanya dari bagian training terpilih; preprocessing sumber tetap digunakan.")
        if source=="Data penelitian" and split!=(70,15,15):
            st.caption("Pembagian alternatif mengubah batas validasi dan pengujian asli. Hasilnya adalah eksperimen terpisah, bukan pengujian independen model final penelitian.")
        if missing:return
        try:
            if source=="Data penelitian":
                original=[pd.read_csv(A/"data"/name) for name in ("train_scaled.csv","validation_scaled.csv","test_scaled.csv")]
                sizes=[len(p) for p in original]
                combined=pd.concat(original,ignore_index=True)
                timestamps=pd.to_datetime(combined.timestamp,errors="raise")
                if not timestamps.is_monotonic_increasing or timestamps.duplicated().any():
                    raise ValueError("Urutan tiga bagian penelitian tidak valid.")
                if tuple(np.cumsum([0]+sizes))!=split_boundaries(len(combined),(70,15,15)):
                    raise ValueError("Batas pembagian asli berbeda dari proporsi 70/15/15. Periksa tiga file penelitian.")
                fit_blob=combined.to_csv(index=False).encode()
            else:fit_blob=blob
            df,x,valid=prepare_data(fit_blob,meta)
        except Exception as exc:
            st.warning("Dataset belum memenuhi persyaratan model.");st.code(str(exc));return
        if source=="Data penelitian":st.caption(f"Seluruh {fmt_num(len(df),0)} baris penelitian dengan pembagian {split_name}. Data testing eksperimen hanya digunakan untuk evaluasi.")
        st.dataframe(partition_summary(df,split),hide_index=True,use_container_width=True)
        try:
            preview_x,preview_meta=x,meta
            if refit:
                scaler=fit_experiment_scaling(df,x,meta,split)
                preview_x=apply_experiment_scaling(x,scaler)
                preview_meta={**meta,"scaler_y":scaler["target"]}
            parts=experimental_windows(df,preview_x,valid,preview_meta,128,split=split)
        except Exception as exc:
            st.warning("Dataset belum cukup untuk pelatihan: "+str(exc));return
        st.success(f"Data siap digunakan · {len(valid):,} jendela input valid")
        if st.button("Gunakan dataset ini",type="primary",key="review_to_train"):
            st.session_state["review_dataset"]={"blob":fit_blob,"source":source,"split_name":split_name,"digest":hashlib.sha256(fit_blob+split_name.encode()).hexdigest(),"refit":refit}
            st.session_state.pop("wc_config",None)
            st.session_state.update(wc_page="Konfigurasi Model")
            st.rerun()


def dataset_review():
    st.title("Dataset & Eksplorasi")
    st.caption("Periksa karakteristik data meteorologi dan siapkan sumber data untuk pemodelan.")
    try:meta,_,_=read_contract(A)
    except Exception as exc:
        st.error("Metadata penelitian belum lengkap.");st.code(str(exc));return
    sample=A/"data"/"train_scaled.csv"
    with st.container(border=True):
        st.subheader("Sumber data meteorologi")
        source=st.radio("Sumber data",["Data penelitian","Unggah CSV"],horizontal=True,key="review_source")
        blob=None
        if source=="Data penelitian":
            parts={label:A/"data"/name for label,name in [("Data training","train_scaled.csv"),("Data validation","validation_scaled.csv"),("Data testing","test_scaled.csv")]}
            if not all(p.is_file() for p in parts.values()):
                st.warning("Ketiga bagian data penelitian diperlukan untuk tinjauan keseluruhan.");return
            scope=st.selectbox("Data yang ditampilkan",["Keseluruhan data",*parts],key="review_scope")
            if scope=="Keseluruhan data":
                all_data=pd.concat([pd.read_csv(p) for p in parts.values()],ignore_index=True).sort_values("timestamp")
                blob=all_data.to_csv(index=False).encode()
                if len(all_data)==99724:st.caption("Data awal penelitian: 99.720 laporan METAR · Setelah regularisasi: 99.724 titik waktu.")
            else:blob=parts[scope].read_bytes()
            st.caption("Pilihan tampilan hanya untuk eksplorasi. Eksperimen menggunakan keseluruhan dataset sesuai proporsi yang dipilih.")
        else:
            uploaded=st.file_uploader("Pilih CSV hasil preprocessing",type=["csv"],key="review_upload")
            if uploaded:blob=uploaded.getvalue()
            st.caption("Gunakan format *_scaled.csv dengan scaler penelitian dan timestamp UTC. Data METAR mentah belum dapat diproses langsung.")
            if sample.is_file():
                st.download_button("Unduh contoh data",pd.read_csv(sample,nrows=1500).to_csv(index=False).encode(),"contoh_dataset_WindCast.csv","text/csv",key="review_template")
        if blob is None:return
    try:raw=pd.read_csv(BytesIO(blob))
    except Exception as exc:
        st.error("CSV tidak dapat dibaca.");st.code(str(exc));return
    if raw.empty:st.warning("Dataset kosong.");return
    stamps,actual,quality,irregular,missing=dataset_quality(raw,meta)
    with st.container(border=True):
        st.subheader("Karakteristik pengamatan")
        c=st.columns(3)
        c[0].metric("Jumlah baris",f"{len(raw):,}".replace(",","."))
        c[1].metric("Jumlah kolom",len(raw.columns))
        c[2].metric("Pengamatan angin valid",f"{actual.notna().sum():,}".replace(",","."))
        if stamps.notna().any():st.caption(f"Periode: {fmt_date(stamps.min())} – {fmt_date(stamps.max())}")
        with st.expander("Lihat sampel data"):
            st.caption("Tabel berisi fitur siap model; sebagian kolom telah dinormalisasi. Kecepatan aktual dalam knot tersimpan di target_aktual_kt.")
            st.dataframe(wib_table(raw.head(30)),hide_index=True,use_container_width=True)
    confirm_dataset(source,blob,sample,meta,missing)
    with st.container(border=True):
        st.subheader("Pemeriksaan kualitas data")
        c=st.columns(3)
        c[0].metric("Timestamp tidak valid",int(stamps.isna().sum()))
        c[1].metric("Timestamp duplikat",int(stamps[stamps.notna()].duplicated().sum()))
        c[2].metric("Interval tidak reguler",irregular)
        if "gap_panjang" in raw:
            st.caption(f"Baris bertanda gap panjang: {int((pd.to_numeric(raw.gap_panjang,errors='coerce')==1).sum()):,}.")
        st.caption("Nilai kosong dihitung pada CSV yang tersedia setelah preprocessing, bukan pada METAR mentah.")
        st.dataframe(quality,hide_index=True,use_container_width=True)
        if missing:st.warning("Kolom wajib yang belum tersedia: "+", ".join(missing))
    if actual.notna().any():
        with st.container(border=True):
            st.subheader("Statistik kecepatan angin")
            v=actual.dropna()
            c=st.columns(4)
            for col,label,val in zip(c,["Rata-rata","Median","Minimum","Maksimum"],[v.mean(),v.median(),v.min(),v.max()]):
                col.metric(label,fmt_num(val,2)+" kt")
            st.caption(f"Standar deviasi: {fmt_num(v.std(),2)} knot · Berdasarkan target pengamatan aktual, tanpa imputasi nilai kosong.")
            # Limit serialization by drawing the histogram from full-data bin counts.
            counts,edges=np.histogram(v,bins=30)
            hist=pd.DataFrame({"Awal":edges[:-1],"Akhir":edges[1:],"Frekuensi":counts})
            st.altair_chart(alt.Chart(hist).mark_bar(color="#128B99").encode(
                x=alt.X("Awal:Q",bin="binned",title="Kecepatan angin (knot)"),x2="Akhir:Q",
                y=alt.Y("Frekuensi:Q",title="Frekuensi")),use_container_width=True)
            most=int(np.argmax(counts))
            interpretation(f"Pengamatan terbanyak berada pada kelas {fmt_num(edges[most],2)}–{fmt_num(edges[most+1],2)} knot, dengan {counts[most]:,} pengamatan ({fmt_num(100*counts[most]/len(v),1)}% dari pengamatan valid). Bentuk histogram memperlihatkan frekuensi setiap interval kecepatan.")
            box_data=pd.DataFrame({"Kecepatan (knot)":v if len(v)<=5000 else v.sample(5000,random_state=42)})
            st.altair_chart(alt.Chart(box_data).mark_boxplot(color="#2563B5",size=45).encode(
                x=alt.X("Kecepatan (knot):Q",title="Kecepatan angin (knot)")).properties(height=150),use_container_width=True)
            if len(v)>5000:st.caption("Boxplot menggunakan sampel acak 5.000 pengamatan; statistik ringkas dan histogram memakai seluruh pengamatan valid.")
            bv=box_data.iloc[:,0]; q1,q3=bv.quantile([.25,.75]); iqr=q3-q1
            interpretation(f"Separuh data berada di antara {fmt_num(q1,2)} dan {fmt_num(q3,2)} knot. Sebanyak {int(((bv<q1-1.5*iqr)|(bv>q3+1.5*iqr)).sum()):,} titik sampel berada di luar batas 1,5 IQR. Titik tersebut merupakan pengamatan yang relatif jauh dari sebaran utama dan tidak otomatis dianggap kesalahan data.")
        with st.container(border=True):
            st.subheader("Pola temporal angin")
            period=st.radio("Resolusi grafik",["Rata-rata harian (seluruh periode)","Interval 30 menit (7 hari terakhir)"],horizontal=True,key="review_resolution")
            series=pd.DataFrame({"timestamp":stamps,"Kecepatan angin":actual}).dropna(subset=["timestamp"]).sort_values("timestamp")
            series=series.groupby("timestamp")["Kecepatan angin"].mean().to_frame()
            if not series.empty:
                if period.startswith("Rata-rata"):
                    # Aggregate into calendar days in WIB, then return UTC timestamps to shared chart helper.
                    series.index=series.index.tz_convert("Asia/Jakarta")
                    series=series.resample("D").mean()
                    series.index=series.index.tz_convert("UTC")
                else:series=series.loc[series.index>=series.index.max()-pd.Timedelta(days=7)]
                utc_line_chart(series,"Waktu pengamatan (WIB)","Kecepatan angin (knot)",["#087E8B"])
                series_interpretation(series, "Rata-rata harian" if period.startswith("Rata-rata") else "Kecepatan angin pada periode terpilih")
    with st.container(border=True):
        st.subheader("Hubungan antarvariabel")
        candidates=[f for f in meta["fitur_full_model"] if f in raw]
        defaults=[f for f in ["suhu_C","titik_embun_C","tekanan_hPa","arah_sin","arah_cos","gust_kt"] if f in candidates]
        cols=st.multiselect("Fitur meteorologi",candidates,default=defaults,key="review_corr_features")
        numeric=raw[cols].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
        numeric["Angin aktual (kt)"]=actual
        if len(numeric.columns)>=2:
            corr=numeric.corr(method="pearson",min_periods=3)
            long=corr.rename_axis("Variabel 1").reset_index().melt(id_vars="Variabel 1",var_name="Variabel 2",value_name="Korelasi")
            st.altair_chart(alt.Chart(long).mark_rect().encode(
                x=alt.X("Variabel 1:N",title=None,axis=alt.Axis(labelAngle=-40)),
                y=alt.Y("Variabel 2:N",title=None),
                color=alt.Color("Korelasi:Q",scale=alt.Scale(domain=[-1,0,1],range=["#D97706","#F4F7FA","#087E8B"])),
                tooltip=["Variabel 1","Variabel 2",alt.Tooltip("Korelasi:Q",format=".3f")]),use_container_width=True)
            st.caption("Korelasi Pearson dihitung pada fitur siap model (sebagian telah diskalakan). Nilai kosong dapat muncul pada variabel konstan.")
            relation=corr["Angin aktual (kt)"].drop("Angin aktual (kt)").dropna()
            if not relation.empty:
                feature=relation.abs().idxmax(); val=relation.loc[feature]
                interpretation(f"{feature} memiliki korelasi linear terkuat dengan angin aktual (r = {fmt_num(val,3)}). Tanda koefisien menunjukkan arah hubungan, sementara besarnya nilai absolut menunjukkan kekuatan hubungan linear. Korelasi tidak membuktikan hubungan sebab-akibat.")
            with st.expander("Matriks korelasi"):
                st.dataframe(corr.round(3),use_container_width=True)
        else:st.info("Pilih minimal satu fitur untuk dibandingkan dengan angin aktual.")


def landing_page():
    home()
    st.button("Mulai eksperimen model",on_click=go_to,args=("Tinjauan Dataset",),key="home_experiment",type="primary")

def go_to(page):
    st.session_state["wc_page"]=page

def config_page():
    st.title("Konfigurasi Model")
    reviewed=st.session_state.get("review_dataset")
    if not reviewed:
        st.info("Pilih atau unggah dataset terlebih dahulu.")
        st.button("Pilih dataset",on_click=go_to,args=("Tinjauan Dataset",),key="cfg_need_data")
        return
    try:meta,lock,vm=read_contract(A)
    except Exception as exc:
        st.error("Paket penelitian belum lengkap.");st.code(str(exc));return
    split_name=reviewed["split_name"]
    st.caption(f"Sumber: {reviewed['source']} · Pembagian {split_name}")
    with st.container(border=True):
        st.subheader("Pemilihan model")
        preset=st.selectbox("Model prediksi",list(MODELS),index=MODELS.index(lock["Selected_Model"]),key="train_model")
        cfg=lock["Models"][preset]["Config"]
        modes=["Hyperparameter hasil penelitian","Hyperparameter manual"]
        if "GA-" in preset:modes.append("Optimasi ulang Genetic Algorithm")
        mode=st.radio("Pengaturan model",modes,horizontal=True,key="train_mode_"+preset)
    key="training32_"+preset+"_"+mode
    with st.container(border=True):
        ga_mode=mode=="Optimasi ulang Genetic Algorithm"
        manual=mode=="Hyperparameter manual"
        research=mode=="Hyperparameter hasil penelitian"
        params={k:cfg[k] for k in ("units","learning_rate","dropout_rate","batch_size")}
        params.update(epochs=int(cfg.get("epochs",30)),patience=int(cfg.get("patience",10)),
                      seed=int(cfg.get("seed",cfg.get("Seed",42))))
        ga=None
        if research:
            st.subheader("Hyperparameter hasil penelitian")
            st.dataframe(model_parameter_table(params,preset),hide_index=True,use_container_width=True)
            st.caption("Model dilatih ulang menggunakan hyperparameter yang sama dengan notebook penelitian.")
        elif manual:
            st.subheader("Hyperparameter pelatihan")
            c=st.columns(2)
            params["units"]=c[0].slider(units_label(preset),32,128,int(cfg["units"]),step=32,key=key+"_units")
            params["learning_rate"]=c[1].number_input("Learning rate",.0001,.01,float(cfg["learning_rate"]),step=.0001,format="%.10f",key=key+"_lr")
            params["dropout_rate"]=c[0].number_input("Dropout",0.,.5,float(cfg["dropout_rate"]),step=.01,format="%.10f",key=key+"_drop")
            params["batch_size"]=c[1].select_slider("Batch size",[32,64,128],value=int(cfg["batch_size"]),key=key+"_bs")
            if "GA-" in preset:st.caption("Nilai awal berasal dari hasil GA penelitian. Mode manual tidak menjalankan pencarian GA baru.")
        else:
            st.subheader("Konfigurasi Genetic Algorithm")
            st.caption("GA menentukan kombinasi terbaik berdasarkan rata-rata RMSE validasi empat horizon.")
            profile=st.radio("Konfigurasi pencarian",["Uji cepat","Konfigurasi GA penelitian","Atur sendiri"],horizontal=True,key=key+"_ga_profile")
            custom=profile=="Atur sendiri"
            full=profile=="Konfigurasi GA penelitian"
            defaults={"population":10 if full else 3,"generations":10 if full else 2,
                      "crossover":.8,"mutation":.1,"tournament":3,"patience":5}
            if custom:
                a,b=st.columns(2)
                pop=a.slider("Population size",3,10,3,key=key+"_pop")
                gen=b.slider("Maximum generations",1,10,2,key=key+"_gen")
                crossover=a.slider("Crossover rate",0.,1.,.8,.05,key=key+"_cross")
                mutation=b.slider("Mutation rate",0.,1.,.1,.05,key=key+"_mut")
                tournament=a.slider("Tournament size",2,3,3,key=key+"_tour")
                ga_pat=b.slider("GA patience",1,5,5,key=key+"_gapat")
                ga={"population":pop,"generations":gen,"crossover":crossover,"mutation":mutation,"tournament":tournament,"patience":ga_pat}
            else:
                ga=defaults
                st.dataframe(pd.DataFrame({"Pengaturan":["Population size","Maximum generations","Crossover rate","Mutation rate","Tournament size","GA patience"],"Nilai":[str(ga[k]) for k in ["population","generations","crossover","mutation","tournament","patience"]]}),hide_index=True,use_container_width=True)
            st.markdown("**Ruang pencarian hyperparameter**")
            st.dataframe(pd.DataFrame({"Hyperparameter":[units_label(preset),"Learning rate","Dropout","Batch size"],
                "Ruang pencarian":["32, 64, 96, 128","0,0001–0,01","0–0,5","32, 64, 128"]}),hide_index=True,use_container_width=True)
            st.caption("Konfigurasi terbaik dari penelitian menjadi salah satu kandidat awal. Nilai akhir ditentukan oleh GA, bukan input manual.")
            if full:
                st.warning("Konfigurasi GA penelitian dapat menjalankan hingga 100 evaluasi kandidat. Pada Streamlit Cloud, proses ini dapat berlangsung lama atau melampaui kapasitas server. Hasil web tetap merupakan eksperimen dengan batas sampel.")
            else:
                st.caption(f"Maksimum {ga['population']*ga['generations']} evaluasi kandidat sebelum pelatihan model akhir.")
        if not research:
            st.markdown("**Pengaturan pelatihan**")
            c=st.columns(2)
            fast_ga=ga_mode and profile!="Konfigurasi GA penelitian"
            pkey=key+("_"+profile if ga_mode else "")
            params["epochs"]=c[0].slider("Epochs per kandidat dan model akhir" if ga_mode else "Epochs maksimum",1,30,3 if fast_ga else int(cfg.get("epochs",30)),key=pkey+"_ep",disabled=ga_mode and full)
            params["patience"]=c[1].slider("Early stopping (patience)",1,10,3 if fast_ga else int(cfg.get("patience",10)),key=pkey+"_pa",disabled=ga_mode and full)
            params["seed"]=int(c[0].number_input("Seed",min_value=0,max_value=2147483647,value=int(params["seed"]),step=1,key=pkey+"_seed",disabled=ga_mode and full))
        vm={**vm,"config":dict(vm["config"])}
        if preset.startswith("VMD-"):
            st.markdown("**Parameter VMD**")
            if research or (ga_mode and full):
                st.write(f"K = {vm['config']['K']} · Alpha = {vm['config']['alpha']:g}")
            else:
                a,b=st.columns(2)
                k=a.slider("Jumlah IMF (K)",2,8,int(vm["config"]["K"]),key=key+"_k")
                alpha=b.select_slider("Alpha",options=[500,1000,2000,3000,4000,5000],value=int(vm["config"]["alpha"]),key=key+"_alpha")
                vm["config"].update(K=int(k),alpha=float(alpha))
            if ga_mode:st.caption("VMD memakai K dan alpha yang ditetapkan; GA mengoptimasi hyperparameter jaringan, bukan parameter VMD.")
        limit=st.selectbox("Batas sekuens pelatihan",[128,256,512,1024,2048],index=1 if ga_mode else 2,key=key+"_limit",
                           help="Batas komputasi eksperimen web, bukan hyperparameter penelitian.")
        st.caption(f"Eksperimen web: pembagian kronologis {split_name}, batas sampel terpilih. Hasil terpisah dari pengujian final notebook.")
        if st.button("Simpan konfigurasi & lanjut",type="primary",key="cfg_confirm"):
            st.session_state["wc_config"]={"digest":reviewed["digest"],"preset":preset,"params":params,"mode":mode,"vm":vm,"ga":ga,"limit":limit,"research":research}
            go_to("Pelatihan Model")
            st.rerun()

def training_page():
    st.title("Pelatihan Model")
    reviewed=st.session_state.get("review_dataset")
    conf=st.session_state.get("wc_config")
    if not reviewed or not conf or conf["digest"]!=reviewed["digest"]:
        st.info("Pilih dataset dan simpan konfigurasi model terlebih dahulu.")
        st.button("Lanjutkan pengaturan",on_click=go_to,args=("Konfigurasi Model" if reviewed else "Tinjauan Dataset",),key="run_need_cfg")
        return
    meta,_,_=read_contract(A)
    blob=reviewed["blob"]
    source=reviewed["source"]
    split_name=reviewed["split_name"]
    split=SPLIT_OPTIONS[split_name]
    preset,params,mode,vm,ga,limit,research=(conf[k] for k in ("preset","params","mode","vm","ga","limit","research"))
    ga_mode=ga is not None
    st.write(f"**Model:** {preset} · **Sumber:** {source} · **Pembagian:** {split_name}")
    st.dataframe(model_parameter_table(params,preset),hide_index=True,use_container_width=True)
    if ga:st.write("Konfigurasi GA",ga)
    if preset.startswith("VMD-"):st.write("Konfigurasi VMD",vm["config"])
    st.caption(f"Batas sekuens: training {limit:,} · validation dan testing masing-masing maksimal {max(64,limit//4):,}. Hasil eksperimen baru tidak menggantikan model final penelitian.")
    st.button("Ubah konfigurasi",on_click=go_to,args=("Konfigurasi Model",),key="run_edit_cfg")
    df,x,valid=prepare_data(blob,meta)
    if st.button("Mulai optimasi & pelatihan" if ga_mode else "Mulai pelatihan model",type="primary",key="train_run"):
        progress=st.progress(0,text="Menyiapkan data…")
        try:
            result=run_manual_experiment(df,x,valid,meta,vm,preset,params,limit,
                lambda fraction,msg:progress.progress(min(1.,max(0.,float(fraction))),text=msg),ga=ga,split=split,refit=reviewed.get("refit",source!="Data penelitian" or split!=(70,15,15)))
            result["run_id"]=hashlib.sha256((str(pd.Timestamp.now())+preset).encode()).hexdigest()[:12]
            result["metrik"]=dated_metrics(result["metrik"],result["prediksi"])
            result["source"]=source
            result["split_name"]=split_name
            result["training_mode"]=mode
            if research:
                result["label"]=preset+" · hyperparameter penelitian (latih ulang)"
                result["prediksi"]["Model"]=result["label"]
            st.session_state["trained_result"]=result
            st.session_state["trained_blob"]=blob if source=="Unggah CSV" else None
            st.session_state.pop("calc_result",None)
            hist=st.session_state.setdefault("wc_history",[])
            test_metrics=result["metrik"].query("Periode == 'Pengujian'")
            hist.append({"ID":result["run_id"],"Tanggal (WIB)":fmt_date(pd.Timestamp.now(tz="UTC")),"Model":preset,"Pengaturan":mode,"Sumber":source,"Pembagian":split_name,"RMSE":float(test_metrics["RMSE (knot)"].mean()),"MAE":float(test_metrics["MAE (knot)"].mean()),"R²":float(test_metrics["R²"].mean()),"metrics":result["metrik"][["Periode","Tanggal target (WIB)","Horizon (menit)","RMSE (knot)","MAE (knot)","R²"]].copy()})
            st.session_state["wc_page"]="Evaluasi Model"
            st.session_state["eval_source"]="Hasil pelatihan sesi ini"
            progress.progress(1.,text="Pelatihan dan evaluasi selesai.")
            st.rerun()
        except Exception as exc:
            progress.empty()
            st.error("Pelatihan belum berhasil. Periksa data, parameter, dan kapasitas server.")
            with st.expander("Detail teknis"):st.code(str(exc))

def evaluation_page():
    st.title("Evaluasi Model")
    section=st.radio("Sumber hasil",["Hasil pelatihan sesi ini","Hasil penelitian"],horizontal=True,key="eval_source")
    if section=="Hasil penelitian":
        research_results()
        return
    saved=st.session_state.get("trained_result")
    if saved is None:
        st.info("Belum ada hasil pelatihan pada sesi ini. Mulai dari Dataset & Eksplorasi.");return
    st.subheader("Hasil pelatihan terakhir")
    st.success(saved["label"]+" berhasil dilatih.")
    st.caption(f"Sumber: {saved['source']} · Pembagian {saved.get('split_name','70 / 15 / 15')} · {saved['n'][0]} sekuens latih · {saved['n'][1]} validasi · {saved['n'][2]} pengujian")
    with st.expander("Konfigurasi model hasil pelatihan"):
        st.dataframe(model_parameter_table(saved["params"],saved["preset"]),hide_index=True,use_container_width=True)
        if saved["vmd"]:st.json(saved["vmd"])
        if saved["ga"]:st.json(saved["ga"])
    tabs=st.tabs(["Evaluasi","Learning curve","Aktual vs prediksi"])
    with tabs[0]:
        metrics=dated_metrics(saved["metrik"][["Periode","Horizon (menit)","RMSE (knot)","MAE (knot)","R²"]],saved["prediksi"])
        test=metrics[metrics.Periode=="Pengujian"]
        cols=st.columns(3)
        for col,label in zip(cols,["RMSE (knot)","MAE (knot)","R²"]):
            col.metric("Rata-rata "+label,fmt_num(test[label].mean(),3))
        if not test.empty:
            interpretation(f"Pada data pengujian, rata-rata RMSE empat horizon adalah {fmt_num(test['RMSE (knot)'].mean(),3)} knot dan rata-rata MAE sebesar {fmt_num(test['MAE (knot)'].mean(),3)} knot. Rata-rata R² antarhorizon mencapai {fmt_num(test['R²'].mean(),3)}.")
        st.subheader("Evaluasi setiap horizon")
        st.dataframe(metrics,hide_index=True,use_container_width=True)
        st.caption("Tanggal target menunjukkan rentang waktu dari pasangan aktual-prediksi yang benar-benar dievaluasi pada setiap horizon.")
        metric_interpretation(metrics)
        download(metrics,"evaluasi_eksperimen.csv","train_metrics")
        if not saved["ga_history"].empty:
            st.markdown("**Perkembangan optimasi GA**")
            st.line_chart(saved["ga_history"].set_index("Generasi")[["RMSE validasi terbaik (knot)"]])
            ga_interpretation(saved["ga_history"],"RMSE validasi terbaik (knot)")
            download(saved["ga_history"],"riwayat_ga_eksperimen.csv","train_ga")
    with tabs[1]:
        history=saved["loss"].copy();history.index=np.arange(1,len(history)+1)
        st.line_chart(history[["loss","val_loss"]],x_label="Epoch",y_label="Loss (MSE)")
        st.dataframe(history.reset_index(names="Epoch"),hide_index=True,use_container_width=True)
        loss_interpretation(history)
        download(history.reset_index(names="Epoch"),"learning_curve_eksperimen.csv","train_loss")
    with tabs[2]:
        f=saved["prediksi"]
        split=st.radio("Periode evaluasi",["Pengujian","Validasi"],horizontal=True,key="train_plot_split")
        horizon=st.selectbox("Jangka waktu prediksi (menit)",HORIZONS,key="train_plot_h")
        selected=f[(f.Periode==split)&(f.Horizon_menit==horizon)].sort_values("Waktu_Target")
        if not selected.empty:
            dates=wib_series(selected.Waktu_Target).dt.date
            choice=st.selectbox("Tanggal target (WIB)",["Seluruh tanggal",*sorted(dates.unique())],key="eval_target_date_"+split+str(horizon))
            if choice!="Seluruh tanggal":selected=selected.loc[dates==choice]
        chart=selected.set_index("Waktu_Target")[["Aktual_kt","Prediksi_kt"]].rename(columns={"Aktual_kt":"Pengamatan aktual","Prediksi_kt":"Prediksi"})
        utc_line_chart(chart,"Waktu prediksi (WIB)","Kecepatan angin (knot)",[OBS_COLOR,PRED_COLOR])
        st.dataframe(display_prediction_table(selected),hide_index=True,use_container_width=True)
        actual_interpretation(selected)
        download(wib_table(selected),"prediksi_eksperimen.csv","train_pred_dl")
    def use_trained():
        st.session_state.update(wc_page="Visualisasi Data",visual_mode="Perhitungan lanjutan",advanced_method="Model hasil pelatihan",
                                advanced_source="Data unggahan pelatihan" if st.session_state.get("trained_blob") is not None else "Data penelitian")
    st.button("Gunakan model ini untuk prediksi",type="primary",on_click=use_trained,key="train_use")
    st.caption("Model hasil pelatihan disimpan selama sesi aktif. Model final penelitian tidak berubah.")

def history_page():
    st.title("Riwayat Eksperimen")
    history=st.session_state.get("wc_history",[])
    if not history:
        st.info("Belum ada eksperimen pada sesi ini.")
        st.button("Mulai eksperimen",on_click=go_to,args=("Tinjauan Dataset",),key="history_start")
        return
    table=pd.DataFrame([{k:v for k,v in row.items() if k not in ("metrics","ID")} for row in history])
    st.dataframe(table,hide_index=True,use_container_width=True)
    download(table,"riwayat_eksperimen.csv","history_dl")
    selected=st.selectbox("Hasil eksperimen",list(range(len(history))),index=len(history)-1,format_func=lambda i:f"{history[i]['Model']} · {history[i]['Tanggal (WIB)']} · Eksperimen {i+1}")
    metrics=history[selected]["metrics"]
    st.dataframe(metrics,hide_index=True,use_container_width=True)
    download(metrics,"evaluasi_"+history[selected]["ID"]+".csv","history_detail_dl")
    st.caption("Riwayat tersedia selama sesi aktif. Unduh hasil untuk menyimpannya.")


def inference():
    st.subheader("Perhitungan lanjutan")
    methods=["Model final"]
    trained=st.session_state.get("trained_result")
    if trained:methods.append("Model hasil pelatihan")
    if st.session_state.get("advanced_method") not in methods:st.session_state["advanced_method"]=methods[0]
    method=st.radio("Mode",methods,horizontal=True,key="advanced_method")
    use_trained=method=="Model hasil pelatihan"
    try: meta,lock,vm=read_contract(A)
    except Exception:
        st.info("Paket model belum lengkap. Prakiraan tersimpan masih bisa dibuka.")
        return
    if use_trained:
        model=trained["label"]
        st.info("Model aktif: "+model)
        cfg=trained["params"]
    else:
        model=st.radio("Pilih model · 8 pilihan",list(MODELS),index=MODELS.index(lock["Selected_Model"]),key="advanced_model",horizontal=True)
        cfg=lock["Models"][model]["Config"]
    with st.expander("Hyperparameter model aktif",expanded=False):
        st.dataframe(model_parameter_table(cfg,trained["preset"] if use_trained else model),hide_index=True,use_container_width=True)
        st.caption("Ubah parameter di menu Konfigurasi Model.")
    sources=["Data penelitian","Unggah CSV"]
    if use_trained and st.session_state.get("trained_blob") is not None:sources.append("Data unggahan pelatihan")
    if st.session_state.get("advanced_source") not in sources:st.session_state["advanced_source"]=sources[0]
    mode=st.radio("Sumber data",sources,horizontal=True,key="advanced_source")
    blob=None
    if mode=="Data penelitian":
        choices=sorted((A/"data").glob("*_scaled.csv"))
        choices=[p for p in choices if p.is_file()]
        if not choices:st.warning("Data penelitian belum tersedia.");return
        labels={"test_scaled.csv":"Data pengujian","validation_scaled.csv":"Data validasi","train_scaled.csv":"Data pelatihan"}
        path=st.selectbox("Periode data",choices,format_func=lambda p:labels.get(p.name,p.name),
                          index=next((i for i,p in enumerate(choices) if p.name=="test_scaled.csv"),0),key="advanced_data_"+method)
        blob=path.read_bytes()
    elif mode=="Data unggahan pelatihan":
        blob=st.session_state["trained_blob"]
    else:
        uploaded=st.file_uploader("Unggah data CSV yang telah melalui preprocessing",type=["csv"],key="advanced_upload")
        st.caption("Gunakan format *_scaled.csv dari penelitian (25 fitur, timestamp dan tersedia_sejak dalam UTC). CSV METAR mentah/hasil parsing perlu diproses dahulu.")
        sample=A/"data"/"test_scaled.csv"
        if sample.is_file():
            template=pd.read_csv(sample).tail(1500)
            st.download_button("Unduh contoh format data (UTC)",template.to_csv(index=False).encode("utf-8"),
                               "contoh_prediksi_scaled_UTC.csv","text/csv",key="advanced_template")
        if uploaded: blob=uploaded.getvalue()
    if blob is None:return
    try: df,x,valid=prepare_data(blob,meta)
    except Exception as exc:
        st.error("Data tidak memenuhi format penelitian.")
        with st.expander("Detail teknis"):st.code(str(exc))
        return
    if not valid:
        st.warning("Riwayat pengamatan belum cukup lengkap untuk prediksi.");return
    digest=hashlib.sha256(blob).hexdigest()
    st.caption(f"{len(df):,} baris · {len(valid):,} jendela input valid")
    dates=sorted({wib_time(t).date() for t in df.timestamp})
    valid_by_time={pd.Timestamp(df.timestamp.iloc[i]):i for i in valid}
    latest_valid=max(valid_by_time)
    c1,c2=st.columns(2)
    day=c1.date_input("Tanggal acuan prediksi (WIB)",wib_time(latest_valid).date(),min_value=dates[0],max_value=dates[-1],key="calc_day_"+digest)
    slots=daily_time_slots(day)
    when=c2.selectbox("Jam acuan prediksi (WIB)",slots,index=default_time_slot(slots,valid_by_time),
                      format_func=fmt_wib,key="calc_clock_"+digest+str(day))
    if when not in valid_by_time:
        st.warning(f"Data input pada {fmt_date(when)} belum tersedia atau belum memenuhi syarat model. Waktu acuan valid terakhir: {fmt_date(latest_valid)}.")
        return
    i=valid_by_time[when]
    st.caption(f"Waktu prediksi: {fmt_date(when+pd.Timedelta(minutes=min(HORIZONS)))} – {fmt_date(when+pd.Timedelta(minutes=max(HORIZONS)))}.")
    compare=False if use_trained else st.checkbox("Bandingkan semua model",key="advanced_all")
    models=list(MODELS) if compare else [model]
    sig=(digest,str(when),tuple(models),trained["run_id"] if use_trained else "final")
    if st.button("Tampilkan prediksi",type="primary",key="calc_button"):
        st.session_state.pop("calc_result",None)
        try:
            with st.spinner("Menghitung perkiraan angin…"):
                result=predict_experiment(trained,make_window(x,i),when,meta) if use_trained else predict(A,make_window(x,i),when,models)
                # Actuals only from the chosen data source, not from unrelated archived data.
                if "target_aktual_kt" in df:
                    result["Aktual_kt"]=result.Waktu_Target.map(df.set_index("timestamp")["target_aktual_kt"])
            st.session_state["calc_result"]=(sig,result)
        except Exception as exc:
            st.error("Prediksi belum dapat dihitung. Periksa kelengkapan paket model.")
            with st.expander("Detail teknis"):st.code(str(exc))
    stored=st.session_state.get("calc_result")
    if stored and stored[0]==sig:
        result=stored[1]
        one=result[result.Model==model]
        if len(models)>1:plot_forecast(result)
        else:prediction_chart(one)
        actual_interpretation(result)
        forecast_cards(one)
        forecast_interpretation(result)
        forecast_table(result,"calc")


def forecast_history(model):
    df=csv_file(R/f"prediksi_testing_{model}.csv",quiet=True)
    if df is None:return None
    for col in ["Waktu_Prediksi","Waktu_Target"]:
        df[col]=pd.to_datetime(df[col],errors="coerce")
    return df.dropna(subset=["Waktu_Prediksi","Waktu_Target"])

@st.cache_data(show_spinner=False, max_entries=24)
def _observation_bounds(path, mtime):
    t = pd.to_datetime(pd.read_csv(path, usecols=["timestamp"]).timestamp, errors="coerce").dropna()
    return (t.min(), t.max()) if len(t) else None

def observation_periods():
    periods = []
    for split in ("test", "validation", "train"):
        path = A / "data" / f"{split}_scaled.csv"
        if path.is_file():
            bounds = _observation_bounds(str(path), path.stat().st_mtime_ns)
            if bounds:
                periods.append((split, *bounds))
    return periods

def daily_observations(day, periods):
    # Local day covers 17:00 UTC on the previous day through 16:59 UTC.
    lo=pd.Timestamp(day)-WIB_OFFSET
    hi=lo+pd.Timedelta(days=1)
    parts = []
    for split, start, end in periods:
        if start < hi and end >= lo:
            df = data_file(split)
            if df is not None and "target_aktual_kt" in df:
                parts.append(df.loc[(df.timestamp>=lo)&(df.timestamp<hi),["timestamp","target_aktual_kt"]])
    if not parts:
        return pd.DataFrame(columns=["timestamp","target_aktual_kt"])
    return pd.concat(parts,ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp")

def stored_forecasts(model):
    archive = forecast_history(model)
    final = forecast_frame(model)
    parts = [df for df in (archive, final) if df is not None and not df.empty]
    if not parts:
        return pd.DataFrame(columns=["Model", "Waktu_Prediksi", "Waktu_Target", "Horizon_menit", "Prediksi_kt", "Aktual_kt"])
    df = pd.concat(parts, ignore_index=True)
    df["Model"] = model
    if "Aktual_kt" not in df:
        df["Aktual_kt"] = np.nan
    df["Horizon_menit"] = pd.to_numeric(df.Horizon_menit, errors="coerce")
    df["Prediksi_kt"] = pd.to_numeric(df.Prediksi_kt, errors="coerce")
    df["Aktual_kt"] = pd.to_numeric(df.Aktual_kt, errors="coerce")
    df = df.loc[df.Horizon_menit.isin(HORIZONS) & np.isfinite(df.Prediksi_kt) &
                ((df.Waktu_Target - df.Waktu_Prediksi).dt.total_seconds() == df.Horizon_menit * 60)]
    df = df.drop_duplicates(["Waktu_Prediksi", "Horizon_menit"], keep="first")
    count = df.groupby("Waktu_Prediksi").Horizon_menit.nunique()
    return df[df.Waktu_Prediksi.isin(count[count == len(HORIZONS)].index)].sort_values(["Waktu_Prediksi", "Horizon_menit"])

def select_forecast_day(periods, archive, key):
    latest = max([end for _, _, end in periods] + ([] if archive.empty else [archive.Waktu_Prediksi.max()]), default=None)
    earliest = min([start for _, start, _ in periods] + ([] if archive.empty else [archive.Waktu_Prediksi.min()]), default=None)
    if latest is None:
        st.info("Data pengamatan dan prediksi belum tersedia.")
        return None, None
    max_day = wib_time(latest).date()
    col1, col2 = st.columns([1.3, 1])
    with col1:
        day = st.date_input("Tanggal pengamatan (WIB)", wib_time(latest).date(), min_value=wib_time(earliest).date(),
                            max_value=max_day, format="DD/MM/YYYY", key=key+"_day")
    daily = daily_observations(day, periods)
    observed = daily.loc[daily.target_aktual_kt.notna(), "timestamp"]
    saved = archive.loc[wib_series(archive.Waktu_Prediksi).dt.date==day, "Waktu_Prediksi"] if not archive.empty else pd.Series([], dtype="datetime64[ns]")
    available = pd.concat([observed, saved], ignore_index=True).dropna()
    available_times = {pd.Timestamp(t) for t in available.unique()}
    slots = daily_time_slots(day)
    with col2:
        origin = st.selectbox("Jam acuan prediksi (WIB)", slots, index=default_time_slot(slots,available_times),
                              format_func=fmt_wib,
                              key=key+"_clock_"+str(day))
    if origin not in available_times:
        st.warning(f"Data pengamatan pada {fmt_date(origin)} belum tersedia. Data penelitian terakhir: {fmt_date(latest)}. Untuk waktu lain, gunakan unggah CSV pada Perhitungan lanjutan.")
        return None, latest
    st.caption(f"Prediksi dari waktu acuan ini: {fmt_date(origin + pd.Timedelta(minutes=min(HORIZONS)))} – {fmt_date(origin + pd.Timedelta(minutes=max(HORIZONS)))}.")
    return pd.Timestamp(origin), latest

def prediction_chart(frame):
    f = frame.copy().sort_values("Horizon_menit")
    local = wib_series(f.Waktu_Target)
    f["Waktu_WIB"] = local.dt.strftime("%H:%M" if local.dt.date.nunique()==1 else "%d/%m %H:%M")
    f["Waktu_UTC"] = f.Waktu_Target.map(fmt_utc_note)
    cols={"Prediksi_kt":"Prediksi"}
    if "Aktual_kt" in f and f.Aktual_kt.notna().any():
        cols["Aktual_kt"]="Pengamatan aktual"
    data = f.rename(columns=cols).melt(id_vars=["Waktu_UTC","Waktu_WIB","Horizon_menit"],
                                           value_vars=list(cols.values()), var_name="Seri", value_name="Kecepatan")
    data = data.dropna(subset=["Kecepatan"])
    labels = f.Waktu_WIB.tolist()
    base = alt.Chart(data).encode(
        x=alt.X("Waktu_WIB:N", sort=labels, title="Waktu prediksi (WIB)", axis=alt.Axis(labelAngle=0, labelPadding=9)),
        y=alt.Y("Kecepatan:Q", title="Kecepatan angin (knot)", scale=alt.Scale(zero=True)),
        color=alt.Color("Seri:N", scale=alt.Scale(domain=list(cols.values()),range=[PRED_COLOR,OBS_COLOR][:len(cols)]),
                        legend=alt.Legend(title=None, orient="top", symbolStrokeWidth=3)),
        tooltip=[alt.Tooltip("Waktu_WIB:N",title="Waktu WIB"),alt.Tooltip("Waktu_UTC:N",title="UTC"),
                 alt.Tooltip("Horizon_menit:Q",title="Menit ke depan"),"Seri:N",
                 alt.Tooltip("Kecepatan:Q",title="Kecepatan (knot)",format=".2f")]
    )
    chart = (base.mark_line(strokeWidth=3.5, point=alt.OverlayMarkDef(size=92,filled=True)).encode(
                 strokeDash=alt.StrokeDash("Seri:N", scale=alt.Scale(domain=list(cols.values()), range=[[7,4] if n=="Prediksi" else [1,0] for n in cols.values()]),legend=alt.Legend(title=None,orient="top"))) +
             base.transform_filter(alt.datum.Seri=="Prediksi").mark_text(dy=-15,fontSize=13,fontWeight=700)
             .encode(text=alt.Text("Kecepatan:Q",format=".2f"))).properties(height=255)
    st.altair_chart(chart, use_container_width=True)

def fill_known_actuals(frame, periods):
    f=frame.copy()
    obs=[]
    for day in wib_series(f.Waktu_Target).dt.date.unique():
        obs.append(daily_observations(day,periods))
    obs=pd.concat(obs,ignore_index=True).drop_duplicates("timestamp").set_index("timestamp")["target_aktual_kt"] if obs else pd.Series(dtype=float)
    actual=f.Waktu_Target.map(obs)
    if "Aktual_kt" not in f:
        f["Aktual_kt"]=actual
    else:
        f["Aktual_kt"]=f.Aktual_kt.fillna(actual)
    return f

def calculate_for_origin(origin, model, periods):
    """Calculate only when a real, causal, complete input window exists."""
    matching = [split for split,start,end in periods if start<=origin<=end]
    if not matching:
        raise ValueError("Tidak ada data pengamatan untuk waktu tersebut.")
    meta,_,_=read_contract(A)
    for split in matching:
        df,x,valid=prepare_data((A/"data"/f"{split}_scaled.csv").read_bytes(),meta)
        indices=df.index[df.timestamp==origin].tolist()
        if indices and indices[0] in valid:
            return predict(A,make_window(x,indices[0]),origin,[model])
    raise ValueError("Jendela input 48 pengamatan berurutan yang memenuhi persyaratan belum tersedia.")

def forecast_by_time(periods):
    selected=locked_model()
    if not selected:
        st.info("Model terpilih belum tersedia.");return
    model=selected
    with st.expander("Pilih model (opsional)"):
        model=st.radio("Model prediksi · 8 pilihan",list(MODELS),index=MODELS.index(selected),key="visual_model",horizontal=True,
                           format_func=lambda m:f"{m} · Model terpilih" if m==selected else m)
    archive=stored_forecasts(model)
    origin, latest=select_forecast_day(periods,archive,"v23_forecast")
    if origin is None:return
    st.markdown("### Prediksi kecepatan angin")
    st.caption(f"Pengamatan acuan: {fmt_date(origin)} · Model {model}")
    f=archive.loc[archive.Waktu_Prediksi==origin].copy()
    sig=(str(origin),model)
    stored=st.session_state.get("v23_computed")
    if f.empty and stored and stored[0]==sig:
        f=stored[1].copy()
    if f.empty:
        if origin>latest:
            st.warning(f"Pengamatan pada {fmt_date(origin)} belum tersedia. Data terakhir: {fmt_date(latest)}. Prediksi hanya dapat dihitung hingga 120 menit dari waktu pengamatan yang tersedia.")
            return
        matching=[split for split,start,end in periods if start<=origin<=end]
        if not matching:
            st.info("Tidak ada data pengamatan atau prediksi tersimpan pada waktu yang dipilih.")
            return
        st.info("Prediksi untuk waktu ini belum tersimpan. Gunakan model terlatih untuk menghitung prediksi dari data yang tersedia.")
        if st.button("Hitung prediksi",type="primary",key="v23_calc"):
            try:
                with st.spinner("Menghitung prediksi…"):
                    f=calculate_for_origin(origin,model,periods)
                st.session_state["v23_computed"]=(sig,f)
            except Exception as exc:
                st.error("Prediksi belum dapat dihitung. Data input atau paket model belum memenuhi persyaratan.")
                with st.expander("Detail teknis"):
                    st.code(str(exc))
                return
        if f.empty:return
    f=fill_known_actuals(f,periods)
    with st.container(border=True):
        prediction_chart(f)
        if not f.Aktual_kt.notna().any():
            st.caption("Pengamatan aktual pada waktu target belum tersedia.")
    actual_interpretation(f)
    forecast_cards(f)
    forecast_interpretation(f)
    with st.expander("Rincian dan unduh hasil prediksi"):
        forecast_table(f,"forecast_by_time")

def history_by_day(periods):
    if not periods:
        st.info("Riwayat pengamatan belum tersedia.");return
    lo=min(start for _,start,_ in periods)
    hi=max(end for _,_,end in periods)
    st.caption(f"Pengamatan tersedia hingga {fmt_date(hi)}.")
    day=st.date_input("Tanggal pengamatan (WIB)",wib_time(hi).date(),min_value=wib_time(lo).date(),
                      max_value=max(wib_time(hi).date(),pd.Timestamp.now(tz="Asia/Jakarta").date()),format="DD/MM/YYYY",key="v23_obs_day")
    daily=daily_observations(day,periods)
    if daily.empty:
        st.info("Tidak ada data pengamatan pada tanggal ini.");return
    observed=daily.target_aktual_kt.dropna()
    cols=st.columns(3)
    cols[0].metric("Rata-rata",fmt_num(observed.mean())+" kt")
    cols[1].metric("Tertinggi",fmt_num(observed.max())+" kt")
    cols[2].metric("Pengamatan tersedia",str(len(observed)))
    st.markdown("### Kecepatan angin teramati")
    utc_line_chart(daily.set_index("timestamp").rename(columns={"target_aktual_kt":"Kecepatan angin"}),
                   "Waktu pengamatan (WIB)","Kecepatan angin (knot)",[OBS_COLOR])
    series_interpretation(daily.set_index("timestamp")["target_aktual_kt"])
    with st.expander("Rincian pengamatan"):
        table=wib_table(daily).rename(columns={"target_aktual_kt":"Kecepatan angin (knot)"})
        st.dataframe(table,hide_index=True,use_container_width=True)
        download(table,"riwayat_angin.csv","obsdl")

def visualization():
    st.title("Prediksi Angin")
    st.caption("Pilih tanggal dan jam pengamatan untuk melihat prediksi angin hingga dua jam ke depan.")
    periods=observation_periods()
    mode=st.radio("Tampilan",["Prediksi angin","Riwayat pengamatan","Perhitungan lanjutan"],
                  horizontal=True,key="visual_mode",label_visibility="collapsed")
    if mode=="Prediksi angin":
        forecast_by_time(periods)
    elif mode=="Riwayat pengamatan":
        history_by_day(periods)
    else:
        inference()

def prediction_page():
    visualization()
    with st.expander("Kategori kondisi angin dan rekomendasi"):
        indicators(show_forecast=False)

def indicators(show_forecast=True):
    st.subheader("Indikator Kondisi Angin")
    st.caption("Kategori kecepatan angin WindCast.")
    f=forecast_frame(locked_model()) if show_forecast else None
    if f is not None:
        st.write("Prediksi berdasarkan pengamatan **"+fmt_date(f.Waktu_Prediksi.iloc[0])+"**")
        forecast_cards(f)
        forecast_interpretation(f)
    for name, bounds, color, message, recommendation in [
        ("Normal","Kurang dari 15 knot","#10806a","Kecepatan angin berada pada kategori normal WindCast.",
         "Tetap pantau informasi cuaca resmi (METAR dan TAF) serta kondisi angin sebelum keberangkatan maupun pendaratan."),
        ("Perlu perhatian","15 hingga kurang dari 25 knot","#9b6108","Kecepatan angin mulai memerlukan perhatian lebih.",
         "Pantau perubahan kecepatan dan arah angin secara berkala. Perhatikan kondisi cuaca yang dapat memengaruhi proses lepas landas dan pendaratan."),
        ("Tinggi","25 knot atau lebih","#bb3546","Kecepatan angin mencapai kriteria angin kencang.",
         "Tingkatkan kewaspadaan, periksa informasi cuaca resmi, dan koordinasikan kondisi penerbangan dengan pihak operasional sesuai prosedur yang berlaku.")]:
        st.markdown(f'<div class="wc-rule" style="--accent:{color}"><b>{name} · {bounds}</b>{message}<div class="wc-recommend"><strong>Rekomendasi:</strong> {recommendation}</div></div>',unsafe_allow_html=True)
    st.markdown("**Acuan rekomendasi**")
    st.write("Kategori mengikuti rancangan penelitian WindCast. Batas 25 knot mengacu pada kriteria cuaca ekstrem BBMKG Wilayah II; rekomendasi pemantauan disusun dengan mengacu pada informasi meteorologi penerbangan BMKG dan pembahasan angin dalam FAA Aviation Weather Handbook.")
    st.markdown("[Laporan Pemantauan BBMKG Wilayah II, Februari 2023, hlm. 53](https://bbmkg2.bmkg.go.id/wp-content/uploads/2023/07/3.-Laptau-Feb-2023-FIX.pdf#page=53)")
    st.markdown("[Surat Edaran BMKG SE.1/DM/II/2025 – METAR, SPECI dan TAF](https://web-aviation.bmkg.go.id/storage/files/15183/SE_OPMET_2025.pdf) · [Informasi meteorologi penerbangan BMKG](https://web-aviation.bmkg.go.id/)")
    st.markdown("[FAA Aviation Weather Handbook, FAA-H-8083-28B, Bab 10 §10.7 – Adverse Winds](https://www.faa.gov/sites/faa.gov/files/FAA-H-8083-28B.pdf#page=131)")
    st.caption("Indikator WindCast merupakan informasi pendukung dan bukan penentu kelayakan penerbangan atau peringatan resmi.")


def comparison():
    st.subheader("Perbandingan performa model")
    split=st.radio("Jenis data",["Validation","Testing"],horizontal=True,
                   format_func=lambda x:{"Validation":"Validasi (pemilihan model)","Testing":"Pengujian akhir"}[x],key="cmp_split").lower()
    summary=csv_file(R/f"ringkasan_{split}.csv")
    df=csv_file(R/f"evaluasi_{split}.csv")
    selected=locked_model()
    if summary is not None:
        if selected and selected in set(summary.Model):
            row=summary.loc[summary.Model==selected].iloc[0]
            c=st.columns(3);c[0].metric("Model terpilih",selected);c[1].metric("RMSE model terpilih",fmt_num(row.Mean_RMSE,4)+" kt");c[2].metric("MAE model terpilih",fmt_num(row.Mean_MAE,4)+" kt")
        st.bar_chart(summary.sort_values("Mean_RMSE").set_index("Model")["Mean_RMSE"],color="#0c92a4",y_label="Rata-rata RMSE (knot)")
        ranks=finite_values(summary["Mean_RMSE"])
        if not ranks.empty:
            idx=ranks.idxmin()
            interpretation(f"Pada data {'validasi' if split=='validation' else 'pengujian'}, {summary.loc[idx,'Model']} memiliki rata-rata RMSE paling rendah ({fmt_num(ranks.loc[idx],4)} knot).")
        st.dataframe(summary,hide_index=True,use_container_width=True)
        download(summary,f"ringkasan_{split}.csv","cmp_summary")
    if df is None:return
    st.caption("Model final dipilih berdasarkan validasi.")
    models=st.multiselect("Model",MODELS,default=list(MODELS),key="cmp_models")
    metric=st.radio("Metrik evaluasi",["RMSE","MAE","R2"],horizontal=True,key="cmp_metric")
    d=df[df.Model.isin(models)]
    if d.empty:return
    chart=d.pivot(index="Horizon_menit",columns="Model",values=metric).sort_index()
    st.line_chart(chart,x_label="Waktu perkiraan (menit)",y_label=metric+(" (knot)" if metric!="R2" else ""))
    values=finite_values(d[metric])
    if not values.empty:
        idx=values.idxmax() if metric=="R2" else values.idxmin()
        unit="" if metric=="R2" else " knot"
        interpretation(f"{d.loc[idx,'Model']} pada {d.loc[idx,'Horizon_menit']} menit memberikan nilai {metric.replace('R2','R²')} terbaik ({fmt_num(values.loc[idx],4)}{unit}).")
    frames=[]
    period_name="Validasi" if split=="validation" else "Pengujian"
    for model in models:
        path=A/"models"/model/"prediksi_validation.csv" if split=="validation" else R/f"prediksi_testing_{model}.csv"
        if path.is_file():
            try:
                f=pd.read_csv(path,usecols=["Waktu_Target","Horizon_menit","Aktual_kt","Prediksi_kt"])
                f["Model"]=model;f["Periode"]=period_name;frames.append(f)
            except (ValueError,OSError):pass
    with_dates=d.assign(Periode=period_name)
    with_dates=dated_metrics(with_dates,pd.concat(frames,ignore_index=True) if frames else None)
    with_dates=with_dates.rename(columns={"Horizon_menit":"Jangka prediksi (menit)","RMSE":"RMSE (knot)","MAE":"MAE (knot)","R2":"R²","Jumlah_Sampel":"Jumlah sampel"})
    st.dataframe(with_dates,hide_index=True,use_container_width=True)
    download(with_dates,f"evaluasi_{split}.csv","cmp_metrics")

def historical():
    st.subheader("Perbandingan pengamatan dan prediksi")
    split=st.radio("Jenis data",["Testing","Validation","Training"],horizontal=True,
                   format_func=lambda x:{"Testing":"Pengujian","Validation":"Validasi","Training":"Pelatihan (sampel)"}[x],key="his_split")
    selected=locked_model()
    defaults=list(dict.fromkeys([m for m in ("LSTM",selected,"VMD-GA-BiLSTM") if m in MODELS]))
    models=st.multiselect("Model",MODELS,default=defaults,key="his_models")
    h=st.selectbox("Waktu perkiraan",HORIZONS,format_func=lambda x:f"{x} menit",key="his_h")
    frames=[]; unavailable=[]
    for m in models:
        path=A/"models"/m/"prediksi_validation.csv" if split=="Validation" else R/(f"prediksi_testing_{m}.csv" if split=="Testing" else f"prediksi_training_subset_{m}.csv")
        df=csv_file(path,quiet=True)
        if df is None:unavailable.append(m);continue
        df=df[df.Horizon_menit==h].copy()
        df["Model"]=m;df["Waktu_Target"]=pd.to_datetime(df.Waktu_Target,errors="coerce")
        frames.append(df.dropna(subset=["Waktu_Target"]))
    if unavailable:st.info("Data belum tersedia untuk: "+", ".join(unavailable))
    if not frames:return
    df=pd.concat(frames,ignore_index=True)
    if df.empty:return
    local=wib_series(df.Waktu_Target)
    lo,hi=local.min().date(),local.max().date()
    span=st.date_input("Rentang tanggal (WIB)",(max(lo,hi-pd.Timedelta(days=14)),hi),min_value=lo,max_value=hi,key="his_dates_"+split)
    if len(span)!=2:return
    df=df[(local.dt.date>=span[0])&(local.dt.date<=span[1])]
    if df.empty:st.info("Tidak ada data untuk tanggal tersebut.");return
    actual=df.groupby("Waktu_Target").Aktual_kt.agg(["min","max"])
    if ((actual["max"]-actual["min"]).abs()>1e-5).any():
        st.error("Nilai pengamatan antar model tidak konsisten.");return
    p=df.pivot(index="Waktu_Target",columns="Model",values="Prediksi_kt")
    p.insert(0,"Pengamatan",actual["min"])
    utc_line_chart(p,"Waktu pengamatan (WIB)","Kecepatan angin (knot)")
    table=wib_table(df)
    st.dataframe(display_prediction_table(df),hide_index=True,use_container_width=True)
    actual_interpretation(df)
    download(table,"aktual_prediksi.csv","his_dl")

def configuration():
    st.subheader("Informasi model dan pelatihan")
    m=st.selectbox("Model",MODELS,key="cfg_model")
    p=A/"models"/m
    cfg=json_file(p/"model_config.json")
    if not cfg:st.info("Konfigurasi model ini belum tersedia.");return
    st.dataframe(pd.DataFrame([(k,str(v)) for k,v in cfg.items()],columns=["Parameter","Nilai"]),hide_index=True,use_container_width=True)
    if m.startswith("VMD-"):
        vmd=json_file(A/"vmd_config.json")
        if vmd:
            with st.expander("Parameter VMD"):st.json(vmd.get("config",{}))
    hist=csv_file(p/"training_history.csv",quiet=True)
    if hist is not None:
        cols=[k for k in ("loss","val_loss") if k in hist]
        if cols:st.line_chart(hist.set_index("Epoch")[cols] if "Epoch" in hist else hist[cols],y_label="Loss")
        st.dataframe(hist,hide_index=True,use_container_width=True)
        loss_interpretation(hist)
        download(hist,"riwayat_pelatihan.csv","cfg_hist")
    if "GA-" in m:
        st.subheader("Optimasi Genetic Algorithm")
        info=json_file(p/"informasi_eksperimen.json") or {}
        cfg_ga=info.get("GA_Config")
        if cfg_ga:
            with st.expander("Konfigurasi GA"):st.json(cfg_ga)
        best=json_file(p/"best_kandidat.json")
        if best:
            with st.expander("Kandidat terbaik"):st.json(best)
        for img, caption in [("konvergensi_ga.png","Perkembangan optimasi GA"),("konvergensi_rmse.png","Perkembangan nilai RMSE")]:
            if (p/img).is_file():st.image(str(p/img),caption=caption,use_container_width=True)
        g=csv_file(p/"riwayat_generasi.csv",quiet=True)
        if g is not None:
            st.dataframe(g,hide_index=True,use_container_width=True)
            ga_interpretation(g,"Best_RMSE_Global")

def archive_interpretation(item, df):
    if df is None or df.empty:return
    if item=="Generalisasi" and "RMSE_Gap" in df:
        gap=finite_values(df.RMSE_Gap)
        if not gap.empty:
            i=gap.abs().idxmin()
            interpretation(f"{df.loc[i,'Model']} memiliki selisih RMSE validasi dan pengujian paling kecil secara absolut ({fmt_num(abs(gap.loc[i]),4)} knot).")
    elif item=="Studi ablation" and "Improvement_pct" in df:
        messages=[]
        for split,g in df.groupby("Dataset",sort=False):
            v=finite_values(g.Improvement_pct)
            if not v.empty:
                i=v.idxmax()
                messages.append(f"{split}: perubahan RMSE paling menguntungkan pada perbandingan {g.loc[i,'Reference']} dan {g.loc[i,'Comparison']} ({fmt_num(v.loc[i],2)}%).")
        interpretation(" ".join(messages))
    elif item=="Karakteristik pelatihan" and "Best_Epoch" in df:
        v=finite_values(df.Best_Epoch)
        if not v.empty:
            interpretation(f"Epoch terbaik antar model berada pada rentang {int(v.min())}–{int(v.max())}.")
    elif item=="Indikasi overfitting" and "RMSE_Gap" in df:
        v=finite_values(df.RMSE_Gap)
        if not v.empty:
            i=v.idxmax()
            interpretation(f"Selisih RMSE pengujian terhadap validasi terbesar adalah {fmt_num(v.loc[i],4)} knot pada {df.loc[i,'Model']}. Selisih ini belum cukup untuk menyimpulkan overfitting.")
    elif item=="Distribusi data" and {"Dataset","mean","std"}.issubset(df):
        v=finite_values(df["mean"])
        if not v.empty:
            interpretation(f"Rata-rata kecepatan angin tertinggi terdapat pada dataset {df.loc[v.idxmax(),'Dataset']} ({fmt_num(v.max(),2)} knot).")
    elif item=="Korelasi IMF" and "Korelasi" in df:
        v=finite_values(df.Korelasi)
        if not v.empty:
            i=v.abs().idxmax()
            interpretation(f"Korelasi terkuat secara absolut pada tabel ini adalah {df.loc[i,'Fitur']} ({df.loc[i,'Dataset']}, {df.loc[i,'Horizon_menit']} menit), dengan r = {fmt_num(v.loc[i],3)}.")
    elif item=="Kontribusi VMD–BiLSTM" and {"VMD-GA-BiLSTM","GA-BiLSTM","Horizon_menit"}.issubset(df):
        a=pd.to_numeric(df["VMD-GA-BiLSTM"],errors="coerce")
        b=pd.to_numeric(df["GA-BiLSTM"],errors="coerce")
        valid=finite_values(a-b)
        if not valid.empty:
            interpretation(f"Pada {int((valid<0).sum())} dari {len(valid)} horizon, VMD-GA-BiLSTM memperoleh RMSE lebih rendah daripada GA-BiLSTM.")


def research_analysis():
    st.subheader("Analisis lanjutan")
    mapping={"Generalisasi":"analisis_generalisasi.csv","Studi ablation":"ablation_analysis.csv",
             "Karakteristik pelatihan":"karakteristik_training.csv","Indikasi overfitting":"analisis_indikasi_overfitting.csv",
             "Distribusi data":"statistik_distribusi_dataset.csv","Korelasi IMF":"analisis_korelasi_imf.csv",
             "Kontribusi VMD–BiLSTM":"analisis_kontribusi_vmd_bilstm.csv"}
    item=st.selectbox("Jenis analisis",list(mapping),key="research_item")
    df=csv_file(R/mapping[item])
    if df is not None:
        st.dataframe(wib_table(df),hide_index=True,use_container_width=True)
        archive_interpretation(item,df)
        download(wib_table(df),mapping[item],"analysis_dl")
    with st.expander("Grafik hasil penelitian"):
        images=sorted(R.glob("*.png"))
        if images:
            f=st.selectbox("Grafik",images,format_func=lambda p:p.stem.replace("_"," "),key="research_img")
            st.image(str(f),use_container_width=True)
        else:st.info("Grafik belum tersedia.")
    with st.expander("Hasil setiap skenario"):
        sid=st.selectbox("Skenario",["1","2","3A","3B","4A","4B"],key="scenario")
        paths=sorted(p for p in (A/"scenarios"/sid).glob("*") if p.suffix in (".csv",".png",".json"))
        if paths:
            file=st.selectbox("Hasil",paths,format_func=lambda p:p.stem.replace("_"," "),key="scenario_file")
            if file.suffix==".png":st.image(str(file),use_container_width=True)
            elif file.suffix==".csv":
                d=csv_file(file)
                if d is not None:st.dataframe(wib_table(d),hide_index=True,use_container_width=True);download(wib_table(d),file.name,"scenario_dl")
            else:st.json(json_file(file) or {})
        else:st.info("Hasil skenario belum tersedia.")

def research_results():
    st.subheader("Hasil penelitian")
    st.caption("Hasil pemodelan final dari notebook skripsi, terpisah dari eksperimen pelatihan di website.")
    page=st.selectbox("Bagian hasil penelitian",["Perbandingan model","Pengamatan vs prediksi","Konfigurasi & pelatihan"],key="research_page")
    {"Perbandingan model":comparison,"Pengamatan vs prediksi":historical,"Konfigurasi & pelatihan":configuration}[page]()


with st.sidebar:
    st.markdown('<div class="wc-brand"><span class="wc-logo">≋</span><div><b>WindCast</b><small>WIND FORECAST</small></div></div>',unsafe_allow_html=True)
    groups=[
        ("",{"Beranda":"Beranda","Tinjauan Dataset":"Dataset & Eksplorasi","Konfigurasi Model":"Konfigurasi Model","Pelatihan Model":"Pelatihan Model","Evaluasi Model":"Evaluasi Model","Visualisasi Data":"Prediksi Angin","Riwayat Eksperimen":"Riwayat Eksperimen"})
    ]
    pages={k:v for _,items in groups for k,v in items.items()}
    if st.session_state.get("wc_page") not in pages:
        st.session_state["wc_page"]="Beranda"
    for i,(group,items) in enumerate(groups):
        if i:st.divider()
        if group:st.markdown(f'<div style="color:#a7d1dd;font-size:.72rem;font-weight:700;letter-spacing:.07em;margin:.1rem 0 .25rem">{group}</div>',unsafe_allow_html=True)
        for nav,label in items.items():
            st.button(label,key="wc_nav_"+nav,type="primary" if st.session_state["wc_page"]==nav else "secondary",
                      use_container_width=True,on_click=lambda target=nav:st.session_state.update({"wc_page":target}))
    page=st.session_state["wc_page"]
    st.divider()
    st.markdown("**Stasiun Juanda (WARR)**")
    st.caption("METAR · OGIMET")
    st.caption("Prakiraan jangka pendek • 30–120 menit")
    st.markdown('<div class="wc-zone"><div class="wc-zone-title">Zona waktu</div><div class="wc-zone-row"><b>UTC</b><span>Waktu METAR</span></div><div class="wc-zone-row"><b>WIB</b><span>UTC + 7 jam</span></div></div>',unsafe_allow_html=True)


try:
    {"Beranda":landing_page,"Visualisasi Data":prediction_page,"Konfigurasi Model":config_page,"Pelatihan Model":training_page,"Evaluasi Model":evaluation_page,"Riwayat Eksperimen":history_page,"Tinjauan Dataset":dataset_review}[page]()
except Exception as exc:
    st.error("Bagian ini belum dapat ditampilkan. Coba kembali ke Beranda atau periksa data yang tersedia.")
    with st.expander("Detail teknis"):st.code(str(exc))
