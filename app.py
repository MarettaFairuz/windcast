"""WindCast 2.3 — antarmuka publik dan ruang penelitian.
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
st.set_page_config(page_title="WindCast | Prediksi Angin Jangka Pendek", page_icon="🌬️", layout="wide",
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
.wc-hero {position:relative;overflow:hidden;border-radius:24px;padding:30px 34px;background:linear-gradient(112deg,#0c3055 0%,#075c76 64%,#0e9b9b 100%);color:#fff;box-shadow:0 12px 34px #16577b22}
.wc-hero-inner{position:relative;z-index:1}
.wc-location{font-size:13px;color:#c5f4f4;font-weight:600;letter-spacing:.04em}
.wc-hero h2 {font-family:Manrope,system-ui,sans-serif!important;color:#fff!important;font-size:clamp(25px,2.7vw,38px);line-height:1.2;margin:.5rem 0 .6rem;max-width:680px;padding:0}
.wc-hero p{color:#cbeef5;margin:0;max-width:650px;font-size:14px}
.wc-hero-metrics{display:grid;grid-template-columns:1.45fr 1fr 1fr;gap:12px;margin-top:24px}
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
[data-testid="stMetric"] {background:#fff;border:1px solid #dceaf0;border-radius:16px;padding:18px}
[data-testid="stMetricValue"] {color:#0b677b}
[data-testid="stVerticalBlockBorderWrapper"] {background:#fff;border-radius:16px}
[data-testid="stDataFrame"] {border-radius:13px;overflow:hidden}
.stButton button[kind="primary"] {background:#087e90;border-color:#087e90;color:white;font-weight:700;border-radius:10px}
@media(max-width:800px){.wc-hero{padding:24px}.wc-hero-metrics{grid-template-columns:1fr 1fr}.wc-hero-stat:first-child{grid-column:span 2}.wc-forecast-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.block-container{padding-top:1.5rem}}
@media(max-width:440px){.wc-hero{padding:18px}.wc-hero-stat{padding:12px}.wc-forecast-grid{gap:8px}.wc-card{padding:13px}.wc-pill{font-size:10px;padding:4px 8px}}
</style>""", unsafe_allow_html=True)

MONTHS = ("","Januari","Februari","Maret","April","Mei","Juni","Juli","Agustus","September","Oktober","November","Desember")

def fmt_date(value, with_time=True):
    t = pd.Timestamp(value)
    if pd.isna(t):
        return "Tidak tersedia"
    return f"{t.day} {MONTHS[t.month]} {t.year}" + (f", {t:%H:%M} UTC" if with_time else "")

def fmt_wib(value):
    original = pd.Timestamp(value)
    if pd.isna(original):
        return "—"
    local = original + pd.Timedelta(hours=7)
    # Tampilkan tanggal WIB jika konversi melintasi tanggal UTC.
    if local.date() != original.date():
        return f"{local.day} {MONTHS[local.month]} {local.year}, {local:%H:%M} WIB"
    return f"{local:%H:%M} WIB"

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
        cards.append(f'<div class="wc-card" style="--accent:{fg}"><div class="wc-time">+{int(r.Horizon_menit)} menit</div><div class="wc-hour">{pd.Timestamp(r.Waktu_Target):%H:%M} UTC</div><div class="wc-time">{escape(fmt_wib(r.Waktu_Target))}</div><div class="wc-value">{fmt_num(r.Prediksi_kt,2)}<span class="wc-unit">knot</span></div>{pill(r.Prediksi_kt)}</div>')
    st.markdown('<div class="wc-forecast-grid">'+"".join(cards)+"</div>", unsafe_allow_html=True)

def forecast_table(df, key):
    if df is None or df.empty: return
    df = df.copy().sort_values(["Model","Horizon_menit"])
    df["Kondisi"] = df.Prediksi_kt.map(lambda x: category(x)[0])
    columns = {"Model":"Model", "Waktu_Prediksi":"Waktu pengamatan (UTC)", "Waktu_Target":"Waktu perkiraan (UTC)",
               "Horizon_menit":"Menit ke depan", "Prediksi_kt":"Prediksi (knot)", "Kondisi":"Kondisi"}
    if "Aktual_kt" in df and df.Aktual_kt.notna().any():
        columns["Aktual_kt"] = "Pengamatan aktual (knot)"
    table = df[list(columns)].rename(columns=columns)
    st.dataframe(table, hide_index=True, use_container_width=True,
                 column_config={"Prediksi (knot)":st.column_config.NumberColumn(format="%.2f")})
    download(table, "prakiraan_angin.csv", key)

def utc_line_chart(frame, x_title, y_title, colors=None):
    """Render timestamps in the METAR time zone UTC, regardless of browser time zone."""
    data = frame.copy()
    series = list(data.columns)
    data.insert(0, "Waktu", pd.to_datetime(data.index, utc=True).strftime("%Y-%m-%dT%H:%M:%SZ"))
    data = data.melt(id_vars="Waktu", var_name="Seri", value_name="Kecepatan")
    data["Waktu_UTC"] = data["Waktu"].str.replace("T"," ",regex=False).str.replace("Z"," UTC",regex=False)
    scale = alt.Scale(domain=series, range=colors) if colors and len(colors)==len(series) else alt.Scale(domain=series)
    alt.data_transformers.disable_max_rows()
    chart = alt.Chart(data).mark_line().encode(
        x=alt.X("Waktu:T", title=x_title, scale=alt.Scale(type="utc"), axis=alt.Axis(format="%d %b %H:%M", labelOverlap=True)),
        y=alt.Y("Kecepatan:Q", title=y_title, scale=alt.Scale(zero=True)),
        color=alt.Color("Seri:N", scale=scale, legend=alt.Legend(title=None, orient="bottom") if len(series)>1 else None),
        tooltip=[alt.Tooltip("Waktu_UTC:N", title="Waktu (UTC)"),"Seri:N",alt.Tooltip("Kecepatan:Q", format=".2f")],
    )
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
        utc_line_chart(p, "Waktu pengamatan / prediksi (UTC)", "Kecepatan angin (knot)", ["#0b667e","#16a69a"] if len(p.columns)==2 else None)
    else:
        utc_line_chart(p, "Waktu prediksi (UTC)", "Kecepatan angin (knot)", ["#0c92a4"] if len(p.columns)==1 else None)

def hero(row, origin):
    speed = row.get("target_aktual_kt", np.nan) if row is not None else np.nan
    date = fmt_date(row.timestamp) if row is not None else "Belum tersedia"
    speed_text = fmt_num(speed, 0) if pd.notna(speed) else "—"
    dir_text, compass_text = direction(row)
    gust_text = gust(row)
    st.markdown(f'''<div class="wc-hero"><div class="wc-hero-inner">
      <div class="wc-location">Bandara Internasional Juanda · WARR</div>
      <h2>Prediksi Angin Jangka Pendek</h2>
      <p>Informasi pengamatan angin dan perkiraan kecepatan angin hingga dua jam ke depan.</p>
      <div class="wc-hero-metrics">
        <div class="wc-hero-stat"><label>Kecepatan angin teramati</label><strong>{escape(speed_text)}</strong> &nbsp;knot<small>Diamati {escape(date)}</small><small>{escape(fmt_wib(row.timestamp)) if row is not None else ""}</small></div>
        <div class="wc-hero-stat"><label>Arah asal angin</label><strong>{escape(dir_text)}</strong><small class="wc-compass">{escape(compass_text)}</small><small>Sudut dari utara geografis</small></div>
        <div class="wc-hero-stat"><label>Hembusan angin (gust)</label><strong class="wc-sm">{escape(gust_text)}</strong><small>Hembusan yang tercatat</small></div>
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
    st.markdown('<div class="wc-callout">Sumber: METAR Juanda (OGIMET). Data pengamatan historis; pembaruan METAR otomatis belum tersedia. Informasi ini bukan dasar keputusan operasional penerbangan.</div>', unsafe_allow_html=True)

@st.cache_data(show_spinner=False, max_entries=5)
def prepare_data(blob, meta):
    return ready_windows(pd.read_csv(BytesIO(blob)),meta)

def inference():
    st.write("Pilih tanggal dan waktu dari data penelitian untuk membuat perkiraan baru menggunakan model yang telah dilatih.")
    try: meta, lock, _ = read_contract(A)
    except Exception:
        st.info("Paket model belum lengkap. Prakiraan tersimpan masih dapat dilihat tanpa menjalankan model.")
        return
    choices = sorted((A/"data").glob("*_scaled.csv"))
    mode = st.radio("Sumber data",["Data penelitian","Unggah data yang sudah disiapkan"],horizontal=True)
    blob = None
    if mode == "Data penelitian" and choices:
        labels={"test_scaled.csv":"Data pengujian","validation_scaled.csv":"Data validasi","train_scaled.csv":"Data pelatihan"}
        path = st.selectbox("Periode data", choices, format_func=lambda p:labels.get(p.name,p.name),
                            index=next((i for i,p in enumerate(choices) if p.name=="test_scaled.csv"),0))
        blob = path.read_bytes()
    elif mode == "Unggah data yang sudah disiapkan":
        uploaded = st.file_uploader("Pilih CSV yang telah melalui preprocessing penelitian",type=["csv"])
        if uploaded: blob=uploaded.getvalue()
        st.caption("Data METAR mentah belum dapat digunakan langsung. Format, normalisasi, urutan fitur, dan zona waktu UTC harus sama dengan penelitian.")
    else:
        st.info("Data penelitian belum tersedia.")
    if blob is None: return
    try: df,x,valid = prepare_data(blob,meta)
    except (ValueError,KeyError,TypeError) as exc:
        st.error("Data tidak memenuhi format penelitian. Periksa file yang digunakan.")
        with st.expander("Detail teknis"): st.code(str(exc))
        return
    if not valid:
        st.warning("Riwayat pengamatan tidak cukup lengkap untuk menghasilkan prediksi.")
        return
    digest=hashlib.sha256(blob).hexdigest()
    dates=sorted({df.timestamp.iloc[i].date() for i in valid})
    day=st.date_input("Tanggal pengamatan (UTC)",dates[-1],min_value=dates[0],max_value=dates[-1],key="calc_day_"+digest)
    indices=[i for i in valid if df.timestamp.iloc[i].date()==day]
    if not indices:
        st.warning("Tidak ada pengamatan yang memenuhi syarat pada tanggal ini.")
        return
    i=st.selectbox("Waktu pengamatan (UTC)",indices,index=len(indices)-1,format_func=lambda k:df.timestamp.iloc[k].strftime("%H:%M"))
    when=df.timestamp.iloc[i]
    models=[lock["Selected_Model"]]
    with st.expander("Pilihan model lanjutan"):
        model=st.selectbox("Model", MODELS, index=MODELS.index(lock["Selected_Model"]),key="calc_m")
        compare=st.checkbox("Bandingkan semua model")
        models=list(MODELS) if compare else [model]
    st.caption("Model menggunakan bobot hasil pelatihan final. Sistem tidak melatih ulang model.")
    sig=(digest,str(when),tuple(models))
    if st.button("Tampilkan prediksi",type="primary",key="calc_button"):
        st.session_state.pop("calc_result",None)
        try:
            with st.spinner("Menghitung perkiraan angin…"):
                result=predict(A,make_window(x,i),when,models)
            st.session_state["calc_result"]=(sig,result)
        except Exception as exc:
            st.error("Prediksi belum dapat dihitung. Pastikan seluruh model dan konfigurasi telah tersedia.")
            with st.expander("Detail teknis"): st.code(str(exc))
    stored=st.session_state.get("calc_result")
    if stored and stored[0]==sig:
        result=stored[1]
        one=result[result.Model==model]
        forecast_cards(one)
        plot_forecast(result)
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
    parts = []
    for split, start, end in periods:
        if start.date() <= day <= end.date():
            df = data_file(split)
            if df is not None and "target_aktual_kt" in df:
                part = df.loc[df.timestamp.dt.date == day, ["timestamp", "target_aktual_kt"]]
                parts.append(part)
    if not parts:
        return pd.DataFrame(columns=["timestamp", "target_aktual_kt"])
    return pd.concat(parts, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp")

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
    max_day = max(latest.date() + pd.Timedelta(days=1), pd.Timestamp.now(tz="UTC").date())
    col1, col2 = st.columns([1.3, 1])
    with col1:
        day = st.date_input("Tanggal pengamatan (UTC)", latest.date(), min_value=earliest.date(),
                            max_value=max_day, format="DD/MM/YYYY", key=key+"_day")
    daily = daily_observations(day, periods)
    observed = daily.loc[daily.target_aktual_kt.notna(), "timestamp"]
    saved = archive.loc[archive.Waktu_Prediksi.dt.date==day, "Waktu_Prediksi"] if not archive.empty else pd.Series([], dtype="datetime64[ns]")
    available = pd.concat([observed, saved], ignore_index=True).dropna()
    slots = pd.date_range(pd.Timestamp(day), periods=48, freq="30min")
    last = available.max() if not available.empty else None
    initial = slots.get_indexer([last], method="pad")[0] if last is not None else 0
    with col2:
        origin = st.selectbox("Jam pengamatan (UTC)", list(slots), index=max(0,int(initial)),
                              format_func=lambda t: f"{t:%H:%M} UTC · {fmt_wib(t)}",
                              key=key+"_time_"+str(day))
    return pd.Timestamp(origin), latest

def prediction_chart(frame):
    f = frame.copy().sort_values("Horizon_menit")
    f["Waktu_UTC"] = f.Waktu_Target.map(lambda t: pd.Timestamp(t).strftime("%H:%M"))
    if f.Waktu_Target.dt.date.nunique()>1:
        f["Waktu_UTC"] = f.Waktu_Target.dt.strftime("%d/%m %H:%M")
    f["Waktu_WIB"] = f.Waktu_Target.map(fmt_wib)
    cols={"Prediksi_kt":"Prediksi"}
    if "Aktual_kt" in f and f.Aktual_kt.notna().any():
        cols["Aktual_kt"]="Pengamatan aktual"
    data = f.rename(columns=cols).melt(id_vars=["Waktu_UTC","Waktu_WIB","Horizon_menit"],
                                           value_vars=list(cols.values()), var_name="Seri", value_name="Kecepatan")
    data = data.dropna(subset=["Kecepatan"])
    labels = f.Waktu_UTC.tolist()
    base = alt.Chart(data).encode(
        x=alt.X("Waktu_UTC:N", sort=labels, title="Waktu prediksi (UTC)", axis=alt.Axis(labelAngle=0, labelPadding=9)),
        y=alt.Y("Kecepatan:Q", title="Kecepatan angin (knot)", scale=alt.Scale(zero=True)),
        color=alt.Color("Seri:N", scale=alt.Scale(domain=list(cols.values()),range=["#0b939e","#e4a23d"][:len(cols)]),
                        legend=alt.Legend(title=None, orient="top", symbolStrokeWidth=3)),
        tooltip=[alt.Tooltip("Waktu_UTC:N",title="Jam UTC"),alt.Tooltip("Waktu_WIB:N",title="Waktu WIB"),
                 alt.Tooltip("Horizon_menit:Q",title="Menit ke depan"),"Seri:N",
                 alt.Tooltip("Kecepatan:Q",title="Kecepatan (knot)",format=".2f")]
    )
    chart = (base.mark_line(strokeWidth=3.5, point=alt.OverlayMarkDef(size=92,filled=True)) +
             base.transform_filter(alt.datum.Seri=="Prediksi").mark_text(dy=-15,fontSize=13,fontWeight=700)
             .encode(text=alt.Text("Kecepatan:Q",format=".2f"))).properties(height=255)
    st.altair_chart(chart, use_container_width=True)

def fill_known_actuals(frame, periods):
    f=frame.copy()
    obs=[]
    for day in f.Waktu_Target.dt.date.unique():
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
        model=st.selectbox("Model prediksi",list(MODELS),index=MODELS.index(selected),key="visual_model",
                           format_func=lambda m:f"{m} · Model terpilih" if m==selected else m)
    archive=stored_forecasts(model)
    origin, latest=select_forecast_day(periods,archive,"v23_forecast")
    if origin is None:return
    st.caption("Tanggal dan jam mengikuti UTC (waktu METAR). Waktu lokal Juanda ditampilkan dalam WIB.")
    st.markdown("### Prediksi kecepatan angin")
    st.caption(f"Pengamatan acuan: {fmt_date(origin)} ({fmt_wib(origin)}) · Model {model}")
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
    day=st.date_input("Tanggal pengamatan (UTC)",hi.date(),min_value=lo.date(),
                      max_value=max(hi.date(),pd.Timestamp.now(tz="UTC").date()),format="DD/MM/YYYY",key="v23_obs_day")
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
                   "Waktu pengamatan (UTC)","Kecepatan angin (knot)",["#0d91a3"])
    with st.expander("Rincian pengamatan"):
        table=daily.rename(columns={"timestamp":"Waktu (UTC)","target_aktual_kt":"Kecepatan angin (knot)"})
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
    st.caption("Kategori kecepatan angin berdasarkan rancangan penelitian, dengan rujukan kriteria cuaca ekstrem BMKG.")
    model=locked_model(); f=forecast_frame(model)
    if f is not None:
        st.write("Prediksi berdasarkan pengamatan **"+fmt_date(f.Waktu_Prediksi.iloc[0])+"**")
        forecast_cards(f)
    for name, bounds, color, message in [
        ("Normal","Kurang dari 15 knot","#10806a","Kecepatan angin berada di bawah batas perhatian yang ditetapkan dalam penelitian."),
        ("Perlu perhatian","15 hingga kurang dari 25 knot","#9b6108","Perhatikan perubahan kecepatan angin dan pantau informasi cuaca resmi. Batas 15 knot merupakan kategori tambahan penelitian."),
        ("Tinggi","25 knot atau lebih","#bb3546","Mencapai batas kecepatan angin dalam kriteria cuaca ekstrem pada Laporan Pemantauan BBMKG Wilayah II, Februari 2023. Pantau peringatan cuaca resmi.")]:
        st.markdown(f'<div class="wc-rule" style="--accent:{color}"><b>{name} · {bounds}</b>{message}</div>',unsafe_allow_html=True)
    st.markdown("**Dasar penetapan kategori**")
    st.write("Batas 25 knot mengacu pada Laporan Pemantauan BBMKG Wilayah II (Februari 2023), lampiran istilah cuaca ekstrem. Batas 15 knot dan tiga label di atas adalah rancangan indikator WindCast, bukan tingkatan peringatan dini resmi BMKG.")
    st.markdown("[Laporan Pemantauan BBMKG Wilayah II, Februari 2023 (referensi 37 proposal)](https://bbmkg2.bmkg.go.id/wp-content/uploads/2023/07/3.-Laptau-Feb-2023-FIX.pdf#page=53)")
    st.markdown("[Peraturan BMKG Nomor 9 Tahun 2022 tentang Penyediaan dan Penyebarluasan Peringatan Dini Cuaca Ekstrem](https://jdih.bmkg.go.id/dokumen/detail/4197)")
    st.caption("Indikator ini bukan peringatan resmi BMKG dan tidak boleh digunakan sebagai dasar tunggal keputusan operasional penerbangan.")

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
    lo,hi=df.Waktu_Target.min().date(),df.Waktu_Target.max().date()
    span=st.date_input("Rentang tanggal (UTC)",(max(lo,hi-pd.Timedelta(days=14)),hi),min_value=lo,max_value=hi,key="his_dates_"+split)
    if len(span)!=2:return
    df=df[(df.Waktu_Target.dt.date>=span[0])&(df.Waktu_Target.dt.date<=span[1])]
    if df.empty:st.info("Tidak ada data untuk tanggal tersebut.");return
    actual=df.groupby("Waktu_Target").Aktual_kt.agg(["min","max"])
    if ((actual["max"]-actual["min"]).abs()>1e-5).any():
        st.error("Nilai pengamatan antar model tidak konsisten.");return
    p=df.pivot(index="Waktu_Target",columns="Model",values="Prediksi_kt")
    p.insert(0,"Pengamatan",actual["min"])
    utc_line_chart(p,"Waktu pengamatan (UTC)","Kecepatan angin (knot)")
    st.dataframe(df,hide_index=True,use_container_width=True)
    download(df,"aktual_prediksi.csv","his_dl")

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
        st.dataframe(df,hide_index=True,use_container_width=True)
        download(df,mapping[item],"analysis_dl")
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
                if d is not None:st.dataframe(d,hide_index=True,use_container_width=True);download(d,file.name,"scenario_dl")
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
        st.write("WindCast merupakan sistem berbasis web untuk menyajikan perkiraan kecepatan angin di Bandara Internasional Juanda hingga dua jam ke depan, pada interval 30 menit.")
        c=st.columns(3);c[0].metric("Model diteliti",len(MODELS));c[1].metric("Waktu perkiraan","30–120 menit");c[2].metric("Model terpilih",locked_model() or "—")
        st.subheader("Sumber data")
        st.write("Laporan METAR Stasiun Meteorologi Juanda (WARR) yang diperoleh melalui OGIMET, kemudian diproses sesuai metode penelitian.")
        st.markdown("[OGIMET](https://www.ogimet.com/)")
        st.subheader("Cara kerja")
        st.write("Model membaca 48 pengamatan berurutan dengan interval 30 menit, mengolah fitur meteorologi, dan menghasilkan empat perkiraan. Model terpilih ditentukan berdasarkan RMSE rata-rata terendah pada data validasi; data pengujian hanya digunakan untuk evaluasi akhir.")
        st.write("Delapan konfigurasi yang dievaluasi: "+", ".join(MODELS)+".")
        st.subheader("Ketersediaan data")
        st.write("Versi ini menggunakan data pengamatan historis dan dapat menghitung prediksi dari data yang sudah diproses. Pengambilan METAR terbaru dan preprocessing otomatis belum diaktifkan. Waktu utama mengikuti pencatatan METAR dalam UTC; waktu lokal Surabaya (WIB) adalah UTC + 7 jam. Kartu prediksi menampilkan kedua zona waktu tanpa mengubah data atau horizon model.")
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
    st.caption("UTC = waktu METAR · WIB = UTC + 7 jam")

try:
    {"Beranda":home,"Visualisasi Data":visualization,"Indikator Kondisi Angin":indicators,"Tentang Sistem":about}[page]()
except Exception as exc:
    st.error("Bagian ini belum dapat ditampilkan. Coba kembali ke Beranda atau periksa data yang tersedia.")
    with st.expander("Detail teknis"):st.code(str(exc))
