"""WindCast 3.1 — antarmuka publik dan ruang penelitian.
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
            st.caption("Grafik memperlihatkan pengamatan 24 jam sebelum waktu prediksi (jika tersedia) dan perkiraan dua jam berikutnya.")
    else:
        st.info("Prakiraan belum bisa ditampilkan. Data hasil penelitian sedang disiapkan.")
    st.markdown('<div class="wc-callout">Sumber data: METAR Juanda (OGIMET).</div>', unsafe_allow_html=True)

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

def experimental_windows(df,x,valid,meta,limit):
    """Chronological, nonoverlapping partitions. Use only real target measurements."""
    if "target_aktual_kt" not in df:
        raise ValueError("Pelatihan membutuhkan kolom target_aktual_kt (kecepatan aktual dalam knot).")
    actual=pd.to_numeric(df.target_aktual_kt,errors="coerce").to_numpy(dtype=float)
    ts=df.timestamp.to_numpy(dtype="datetime64[ns]")
    available=df.tersedia_sejak.to_numpy(dtype="datetime64[ns]")
    bounds=(0,int(.70*len(df)),int(.85*len(df)),len(df))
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

def run_manual_experiment(df,x,valid,meta,vm,preset,params,limit,progress_fn=None):
    from engine import import_sources, inverse_target
    import tensorflow as tf
    # Per-session output; no weights/config files in artifacts are changed.
    parts=experimental_windows(df,x,valid,meta,limit)
    use_vmd=preset.startswith("VMD-")
    # The source models are identical to notebook exports. GA presets supply starting parameters only.
    lstm,bilstm,vmd_batch=import_sources(A,use_vmd)
    if use_vmd:
        if progress_fn: progress_fn(0,"Menyiapkan fitur VMD…")
        parts=[experimental_vmd(part,meta,vm,vmd_batch) for part in parts]
    (Xtr,Ytr,_,_),(Xva,Yva,_,_),(Xte,Yte,indices,actual)=parts
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(int(params["seed"]))
    builder=bilstm if preset.endswith("BiLSTM") else lstm
    model=builder(input_shape=tuple(Xtr.shape[1:]),output_size=4,units=int(params["units"]),
                  dropout_rate=float(params["dropout_rate"]),learning_rate=float(params["learning_rate"]))
    class Progress(tf.keras.callbacks.Callback):
        def on_epoch_end(self,epoch,logs=None):
            if progress_fn:progress_fn((epoch+1)/params["epochs"],f"Pelatihan: epoch {epoch+1}/{params['epochs']}")
    try:
        # Explicit tiny tf.data pipelines prevent excessive thread allocation on CPU hosting.
        opts=tf.data.Options()
        opts.threading.private_threadpool_size=1
        opts.threading.max_intra_op_parallelism=1
        def dataset(X,Y):
            return tf.data.Dataset.from_tensor_slices((X,Y)).batch(int(params["batch_size"])).with_options(opts)
        hist=model.fit(dataset(Xtr,Ytr),validation_data=dataset(Xva,Yva),epochs=int(params["epochs"]),shuffle=False,
                       callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=int(params["patience"]),restore_best_weights=True),Progress()],
                       verbose=0)
        pred=inverse_target(model.predict(dataset(Xte,Yte).map(lambda a,b:a),verbose=0),meta)
        if pred.shape!=actual.shape or not np.isfinite(pred).all():
            raise ValueError("Hasil model tidak valid.")
        label=("VMD-" if use_vmd else "")+("BiLSTM" if preset.endswith("BiLSTM") else "LSTM")+" (manual)"
        rows=[]
        metrics=[]
        for j,h in enumerate(HORIZONS):
            errors=pred[:,j]-actual[:,j]
            ss=np.sum((actual[:,j]-actual[:,j].mean())**2)
            metrics.append({"Horizon (menit)":h,"RMSE (knot)":float(np.sqrt(np.mean(errors**2))),
                            "MAE (knot)":float(np.mean(np.abs(errors))),
                            "R²":float(1-np.sum(errors**2)/ss) if ss>0 else np.nan})
            for k,i in enumerate(indices):
                origin=df.timestamp.iloc[i]
                rows.append({"Model":label,"Waktu_Prediksi":origin,"Waktu_Target":origin+pd.Timedelta(minutes=h),
                             "Horizon_menit":h,"Prediksi_kt":float(pred[k,j]),"Aktual_kt":float(actual[k,j])})
        results=pd.DataFrame(rows)
        return {"prediksi":results,"metrik":pd.DataFrame(metrics),"loss":pd.DataFrame(hist.history),
                "n":[len(Xtr),len(Xva),len(Xte)],"params":dict(params),"preset":preset}
    finally:
        del model
        tf.keras.backend.clear_session()

def manual_experiment(df,x,valid,meta,vm,preset,cfg,digest,study_configs):
    st.subheader("Hyperparameter pelatihan")
    st.caption(f"Model: {preset} · Pilih parameter, lalu latih model baru sebagai eksperimen terpisah.")
    key="hp_26_"+preset
    defaults={k:cfg[k] for k in ("units","learning_rate","dropout_rate","batch_size")}
    # Discrete search space verified in the original GA notebooks (3A, 3B, 4A, 4B).
    # Continuous parameters: discrete menu of actual baseline/final configurations, not a new fabricated grid.
    unit_choices=[32,64,96,128]
    batch_sizes=[32,64,128]
    lr_choices=sorted({float(d["learning_rate"]) for d in study_configs})
    dropout_choices=sorted({float(d["dropout_rate"]) for d in study_configs})
    c=st.columns(2)
    units=c[0].selectbox(units_label(preset),unit_choices,index=unit_choices.index(int(defaults["units"])),key=key+"_u",
                         help=("Jumlah unit LSTM pada setiap arah. Contoh: 64 unit maju dan 64 unit mundur." if preset.endswith("BiLSTM") else "Jumlah unit pada lapisan LSTM untuk mempelajari pola data dari waktu ke waktu."))
    lr=c[1].selectbox("Learning rate",lr_choices,index=lr_choices.index(float(defaults["learning_rate"])),
                      format_func=lambda v:f"{v:.10f}".rstrip("0").rstrip("."),key=key+"_lr",
                      help="Besarnya langkah pembaruan bobot saat pelatihan. Pilihan berasal dari baseline dan kandidat terbaik GA.")
    dropout=c[0].selectbox("Dropout",dropout_choices,index=dropout_choices.index(float(defaults["dropout_rate"])),
                           format_func=lambda v:f"{v:.10f}".rstrip("0").rstrip("."),key=key+"_drop",
                           help="Proporsi keluaran unit yang dinonaktifkan secara acak saat pelatihan untuk membantu mengurangi overfitting. Contoh: 0,2 = 20%.")
    batch=c[1].selectbox("Batch size",batch_sizes,index=batch_sizes.index(int(defaults["batch_size"])),key=key+"_bs",help="Jumlah sekuens yang diproses dalam satu pembaruan bobot model.")
    epochs=c[0].selectbox("Epochs maksimum",[30],key=key+"_ep",help="Batas jumlah putaran pelatihan melalui data latih. Maksimum 30 sesuai notebook.")
    patience=c[1].selectbox("Early stopping (patience)",[10],key=key+"_pa",help="Pelatihan berhenti jika loss validasi tidak membaik selama 10 epoch berturut-turut.")
    seed=c[0].selectbox("Seed",[42],key=key+"_seed",help="Nilai awal pengacakan untuk membantu menjaga keterulangan eksperimen. Seed final: 42.")
    limit=c[1].selectbox("Ukuran sampel eksperimen (GUI)",[256,512,1024,2048],index=1,key=key+"_n",
                         help="Batas sekuens pelatihan untuk server CPU, bukan hyperparameter penelitian. Validasi dan pengujian dipisahkan secara kronologis dari sampel data; bukan evaluasi final.")
    params={"units":int(units),"learning_rate":float(lr),"dropout_rate":float(dropout),"batch_size":int(batch),
            "epochs":int(epochs),"patience":int(patience),"seed":int(seed)}
    if preset.startswith("VMD-"):
        st.caption(f"VMD mengikuti konfigurasi penelitian: K={vm['config']['K']}, alpha={vm['config']['alpha']}.")
    if "GA-" in preset:
        st.caption("Parameter hasil GA digunakan sebagai nilai awal. Mode manual tidak menjalankan optimasi Genetic Algorithm.")
    sig=(digest,preset,tuple(params.items()),limit)
    if st.button("Latih & evaluasi model",type="primary",key="manual_run"):
        st.session_state.pop("manual_result",None)
        progress=st.progress(0,text="Menyiapkan data…")
        try:
            with st.spinner("Pelatihan model berjalan…"):
                result=run_manual_experiment(df,x,valid,meta,vm,preset,params,limit,
                           lambda n,msg:progress.progress(min(1.0,max(0.0,float(n))),text=msg))
            st.session_state["manual_result"]=(sig,result)
            progress.progress(1.0,text="Pelatihan dan evaluasi selesai.")
        except Exception as exc:
            progress.empty()
            st.error("Eksperimen belum berhasil. Periksa format data, sumber model, dan kapasitas server.")
            with st.expander("Detail teknis"):st.code(str(exc))
    saved=st.session_state.get("manual_result")
    if not saved or saved[0]!=sig:return
    result=saved[1]
    st.success("Hasil eksperimen manual tersedia (terpisah dari hasil penelitian final).")
    st.caption(f"Sekuens aktual: {result['n'][0]} pelatihan · {result['n'][1]} validasi · {result['n'][2]} pengujian.")
    st.dataframe(result["metrik"],hide_index=True,use_container_width=True)
    history=result["loss"].copy()
    history.index=np.arange(1,len(history)+1)
    st.line_chart(history[["loss","val_loss"]],x_label="Epoch",y_label="Loss (MSE)")
    f=result["prediksi"]
    origins=sorted(f.Waktu_Prediksi.unique())
    origin=st.selectbox("Waktu contoh hasil pengujian (WIB)",origins,index=len(origins)-1,format_func=fmt_date,key="manual_origin")
    selected=f[f.Waktu_Prediksi==origin].copy()
    prediction_chart(selected);forecast_cards(selected)
    forecast_table(selected,"manual_forecast")
    download(wib_table(f),"prediksi_eksperimen.csv","manual_pred_all")
    download(result["metrik"],"evaluasi_eksperimen.csv","manual_metrics")

def inference():
    st.subheader("Perhitungan lanjutan")
    method=st.radio("Mode",["Model final","Eksperimen hyperparameter"],horizontal=True,key="advanced_method")
    manual=method=="Eksperimen hyperparameter"
    try: meta,lock,vm=read_contract(A)
    except Exception:
        st.info("Paket model belum lengkap. Prakiraan tersimpan masih bisa dibuka.")
        return
    model=st.radio("Pilih model · 8 pilihan",list(MODELS),index=MODELS.index(lock["Selected_Model"]),key="advanced_model",horizontal=True)
    cfg=lock["Models"][model]["Config"]
    if not manual:
        with st.expander("Hyperparameter model final",expanded=True):
            st.dataframe(model_parameter_table(cfg,model),hide_index=True,use_container_width=True)
            st.caption("Parameter menggunakan hasil penelitian. Pilih mode eksperimen untuk mengubahnya dan melatih bobot baru.")
    mode=st.radio("Sumber data",["Data penelitian","Unggah CSV"],horizontal=True,key="advanced_source")
    blob=None
    if mode=="Data penelitian":
        choices=[A/"data"/"train_scaled.csv"] if manual else sorted((A/"data").glob("*_scaled.csv"))
        choices=[p for p in choices if p.is_file()]
        if not choices:st.warning("Data penelitian belum tersedia.");return
        labels={"test_scaled.csv":"Data pengujian","validation_scaled.csv":"Data validasi","train_scaled.csv":"Data pelatihan"}
        path=st.selectbox("Periode data",choices,format_func=lambda p:labels.get(p.name,p.name),
                          index=next((i for i,p in enumerate(choices) if p.name=="test_scaled.csv"),0),key="advanced_data_"+method)
        blob=path.read_bytes()
    else:
        uploaded=st.file_uploader("Unggah data CSV yang telah melalui preprocessing",type=["csv"],key="advanced_upload")
        st.caption("Gunakan format *_scaled.csv dari penelitian (25 fitur, timestamp dan tersedia_sejak dalam UTC). CSV METAR mentah/hasil parsing perlu diproses dahulu.")
        sample=A/"data"/("train_scaled.csv" if manual else "test_scaled.csv")
        if sample.is_file():
            template=pd.read_csv(sample,nrows=1500) if manual else pd.read_csv(sample).tail(1500)
            st.download_button("Unduh contoh format data (UTC)",template.to_csv(index=False).encode("utf-8"),
                               ("contoh_pelatihan_scaled_UTC.csv" if manual else "contoh_prediksi_scaled_UTC.csv"),"text/csv",key="advanced_template")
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
    if manual:
        manual_experiment(df,x,valid,meta,vm,model,cfg,digest,[lock["Models"][m]["Config"] for m in MODELS])
        return
    dates=sorted({wib_time(df.timestamp.iloc[i]).date() for i in valid})
    c1,c2=st.columns(2)
    day=c1.date_input("Tanggal pengamatan (WIB)",dates[-1],min_value=dates[0],max_value=dates[-1],key="calc_day_"+digest)
    indices=[i for i in valid if wib_time(df.timestamp.iloc[i]).date()==day]
    if not indices:
        st.warning("Tidak ada pengamatan yang memenuhi syarat pada tanggal ini.");return
    i=c2.selectbox("Jam pengamatan (WIB)",indices,index=len(indices)-1,
                   format_func=lambda k:fmt_wib(df.timestamp.iloc[k]),key="calc_time_"+digest+str(day))
    when=df.timestamp.iloc[i]
    compare=st.checkbox("Bandingkan semua model",key="advanced_all")
    models=list(MODELS) if compare else [model]
    sig=(digest,str(when),tuple(models))
    if st.button("Tampilkan prediksi",type="primary",key="calc_button"):
        st.session_state.pop("calc_result",None)
        try:
            with st.spinner("Menghitung perkiraan angin…"):
                result=predict(A,make_window(x,i),when,models)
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
        forecast_cards(one)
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
    slots = sorted(pd.Timestamp(t) for t in available.unique())
    if not slots:
        st.info("Tidak ada pengamatan atau prediksi tersimpan pada tanggal ini.")
        return None, latest
    with col2:
        origin = st.selectbox("Jam pengamatan (WIB)", slots, index=len(slots)-1,
                              format_func=fmt_wib,
                              key=key+"_available_time_"+str(day))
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
        if f.Aktual_kt.notna().any():
            st.caption("Garis prediksi dibandingkan dengan pengamatan aktual pada waktu target yang sama.")
        else:
            st.caption("Hanya hasil prediksi ditampilkan karena pengamatan aktual pada waktu target belum tersedia.")
    forecast_cards(f)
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
    with st.expander("Rincian pengamatan"):
        table=wib_table(daily).rename(columns={"target_aktual_kt":"Kecepatan angin (knot)"})
        st.dataframe(table,hide_index=True,use_container_width=True)
        download(table,"riwayat_angin.csv","obsdl")

def visualization():
    st.title("Visualisasi Data")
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

def indicators():
    st.title("Indikator Kondisi Angin")
    st.caption("Kategori kecepatan angin WindCast.")
    model=locked_model(); f=forecast_frame(model)
    if f is not None:
        st.write("Prediksi berdasarkan pengamatan **"+fmt_date(f.Waktu_Prediksi.iloc[0])+"**")
        forecast_cards(f)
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
        st.dataframe(summary,hide_index=True,use_container_width=True)
        download(summary,f"ringkasan_{split}.csv","cmp_summary")
    if df is None:return
    st.caption("RMSE dan MAE mengukur kesalahan prediksi; semakin kecil semakin baik. R² mengukur daya jelas model. Model dipilih hanya dari validation.")
    models=st.multiselect("Model",MODELS,default=list(MODELS),key="cmp_models")
    metric=st.radio("Metrik evaluasi",["RMSE","MAE","R2"],horizontal=True,key="cmp_metric")
    d=df[df.Model.isin(models)]
    if d.empty:return
    chart=d.pivot(index="Horizon_menit",columns="Model",values=metric).sort_index()
    st.line_chart(chart,x_label="Waktu perkiraan (menit)",y_label=metric+(" (knot)" if metric!="R2" else ""))
    st.dataframe(d,hide_index=True,use_container_width=True)
    download(d,f"evaluasi_{split}.csv","cmp_metrics")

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
    st.dataframe(table,hide_index=True,use_container_width=True)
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
        if g is not None:st.dataframe(g,hide_index=True,use_container_width=True)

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
    with st.expander("Audit eksperimen"):
        files=sorted(R.glob("audit*.csv"))
        if files:
            f=st.selectbox("Audit",files,format_func=lambda p:p.stem.replace("_"," "),key="audit_file")
            d=csv_file(f)
            if d is not None:st.dataframe(d,hide_index=True,use_container_width=True);download(d,f.name,"audit_dl")

def about():
    st.title("Tentang Sistem")
    st.caption("Metode, sumber data, dan transparansi hasil penelitian WindCast.")
    tab=st.radio("Bagian",["Informasi sistem","Hasil penelitian"],horizontal=True,key="about_tab")
    if tab=="Informasi sistem":
        st.subheader("Peramalan angin jangka pendek")
        st.write("WindCast merupakan sistem berbasis web untuk menyajikan perkiraan kecepatan angin di Bandara Internasional Juanda hingga dua jam ke depan, pada interval 30 menit. Sistem ini menyediakan informasi pendukung bagi pilot, maskapai, dan pihak operasional bandara serta dapat diakses oleh masyarakat umum.")
        c=st.columns(3);c[0].metric("Model diteliti",len(MODELS));c[1].metric("Waktu perkiraan","30–120 menit");c[2].metric("Model terpilih",locked_model() or "—")
        st.subheader("Sumber data")
        st.write("Laporan METAR Stasiun Meteorologi Juanda (WARR) yang diperoleh melalui OGIMET, kemudian diproses sesuai metode penelitian.")
        st.markdown("[OGIMET](https://www.ogimet.com/)")
        st.subheader("Cara kerja")
        st.write("Model membaca 48 pengamatan berurutan dengan interval 30 menit, mengolah fitur meteorologi, dan menghasilkan empat perkiraan. Model terpilih ditentukan berdasarkan RMSE rata-rata terendah pada data validasi; data pengujian hanya digunakan untuk evaluasi akhir.")
        st.write("Delapan konfigurasi yang dievaluasi: "+", ".join(MODELS)+".")
        st.subheader("Ketersediaan data")
        st.write("Versi ini menggunakan data pengamatan historis dan dapat menghitung prediksi dari data yang sudah diproses. Pengambilan METAR terbaru dan preprocessing otomatis belum diaktifkan. Seluruh waktu di halaman utama, grafik, filter tanggal dan tabel ditampilkan dalam WIB. Data asli dan proses model tetap menggunakan waktu METAR (UTC).")
        st.caption("WindCast adalah luaran penelitian, bukan layanan resmi meteorologi atau navigasi penerbangan.")
    else:
        page=st.selectbox("Bagian hasil penelitian",["Perbandingan model","Pengamatan vs prediksi","Konfigurasi & pelatihan","Analisis lanjutan"],key="research_page")
        {"Perbandingan model":comparison,"Pengamatan vs prediksi":historical,"Konfigurasi & pelatihan":configuration,"Analisis lanjutan":research_analysis}[page]()

with st.sidebar:
    st.markdown('<div class="wc-brand"><span class="wc-logo">≋</span><div><b>WindCast</b><small>WIND FORECAST</small></div></div>',unsafe_allow_html=True)
    pages={"Beranda":"Beranda","Visualisasi Data":"Visualisasi Data","Indikator Kondisi Angin":"Kondisi Angin","Tentang Sistem":"Tentang Sistem"}
    if st.session_state.get("wc_page") not in pages:
        st.session_state["wc_page"] = "Beranda"
    for nav, label in pages.items():
        st.button(label, key="wc_nav_" + nav, type="primary" if st.session_state["wc_page"] == nav else "secondary",
                  use_container_width=True, on_click=lambda target=nav: st.session_state.update({"wc_page":target}))
    page=st.session_state["wc_page"]
    st.divider()
    st.markdown("**Stasiun Juanda (WARR)**")
    st.caption("METAR · OGIMET")
    st.caption("Prakiraan jangka pendek • 30–120 menit")
    st.markdown('<div class="wc-zone"><div class="wc-zone-title">Zona waktu</div><div class="wc-zone-row"><b>UTC</b><span>Waktu METAR</span></div><div class="wc-zone-row"><b>WIB</b><span>UTC + 7 jam</span></div></div>',unsafe_allow_html=True)


try:
    {"Beranda":home,"Visualisasi Data":visualization,"Indikator Kondisi Angin":indicators,"Tentang Sistem":about}[page]()
except Exception as exc:
    st.error("Bagian ini belum dapat ditampilkan. Coba kembali ke Beranda atau periksa data yang tersedia.")
    with st.expander("Detail teknis"):st.code(str(exc))
