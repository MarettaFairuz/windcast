"""WindCast 2.0 — antarmuka publik dan ruang penelitian.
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
import streamlit as st
from engine import MODELS, HORIZONS, read_contract, read_json, ready_windows, make_window, predict

ROOT = Path(__file__).resolve().parent
A, R = ROOT / "artifacts", ROOT / "artifacts" / "results"
st.set_page_config(page_title="WindCast | Prakiraan Angin", page_icon="🌬️", layout="wide",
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
[data-testid="stSidebar"] [role="radiogroup"] {gap:.4rem}
[data-testid="stSidebar"] [role="radiogroup"] label {
  border:1px solid transparent;border-radius:12px;padding:.65rem .7rem;background:transparent;
  transition:background .15s;min-height:47px
}
[data-testid="stSidebar"] [role="radiogroup"] label p {color:#ecfaff!important;font-weight:600;font-size:.94rem}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#ffffff16}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#18a9ac35;border-color:#65e4df55}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:#b4d9e4!important}
[data-testid="stSidebar"] hr {border-color:#ffffff35}
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {color:#fff}
.wc-brand{display:flex;align-items:center;gap:11px;margin-bottom:1.4rem}
.wc-logo {background:#14b8a6;border-radius:13px;width:44px;height:44px;display:grid;place-items:center;font-size:25px;color:white;box-shadow:0 3px 18px #00c4ba39}
.wc-brand b{font-family:Manrope,system-ui,sans-serif;color:#fff;font-size:1.45rem;letter-spacing:-.04em}
.wc-brand small{display:block;color:#a9d4e3;font-size:.72rem;letter-spacing:.04em}
.wc-hero {position:relative;overflow:hidden;border-radius:24px;padding:30px 34px;background:linear-gradient(112deg,#0c3055 0%,#075c76 64%,#0e9b9b 100%);color:#fff;box-shadow:0 12px 34px #16577b22}
.wc-hero::after {content:"";position:absolute;inset:-95px -80px auto auto;width:430px;height:430px;border-radius:50%;border:1px solid #c3f9ed35;box-shadow:0 0 0 25px #fff1,0 0 0 65px #fff1,0 0 0 110px #fff1;pointer-events:none}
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
.wc-archive{display:inline-block;padding:5px 10px;background:#ffffff22;border-radius:7px;font-weight:600;font-size:12px;color:#fff;margin-bottom:12px}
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
    return f"{t.day} {MONTHS[t.month]} {t.year}" + (f", {t:%H:%M}" if with_time else "")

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
    if row is None or row.get("arah_missing", 1) == 1: return "—"
    if row.get("arah_tenang", 0) == 1: return "Tenang"
    if row.get("arah_variabel", 0) == 1: return "Bervariasi"
    s, c = row.get("arah_sin", np.nan), row.get("arah_cos", np.nan)
    if not np.isfinite([s,c]).all() or math.hypot(s,c) < 0.5: return "—"
    angle = round(math.degrees(math.atan2(s, c))) % 360
    compass = ["U","TL","T","TG","S","BD","B","BL"][int((angle+22.5)//45)%8]
    return f"{angle}° {compass}"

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
        cards.append(f'<div class="wc-card" style="--accent:{fg}"><div class="wc-time">+{int(r.Horizon_menit)} menit</div><div class="wc-hour">{pd.Timestamp(r.Waktu_Target):%H:%M}</div><div class="wc-value">{fmt_num(r.Prediksi_kt,2)}<span class="wc-unit">knot</span></div>{pill(r.Prediksi_kt)}</div>')
    st.markdown('<div class="wc-forecast-grid">'+"".join(cards)+"</div>", unsafe_allow_html=True)

def forecast_table(df, key):
    if df is None or df.empty: return
    df = df.copy().sort_values(["Model","Horizon_menit"])
    df["Kondisi"] = df.Prediksi_kt.map(lambda x: category(x)[0])
    columns = {"Model":"Model", "Waktu_Prediksi":"Waktu pengamatan", "Waktu_Target":"Waktu perkiraan",
               "Horizon_menit":"Menit ke depan", "Prediksi_kt":"Prediksi (knot)", "Kondisi":"Kondisi"}
    table = df[list(columns)].rename(columns=columns)
    st.dataframe(table, hide_index=True, use_container_width=True,
                 column_config={"Prediksi (knot)":st.column_config.NumberColumn(format="%.2f")})
    download(table, "prakiraan_angin.csv", key)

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
        st.line_chart(p, x_label="Waktu (arsip)", y_label="Kecepatan angin (knot)", color=["#0b667e","#16a69a"] if len(p.columns)==2 else None)
    else:
        st.line_chart(p, x_label="Waktu (arsip)", y_label="Kecepatan angin (knot)",
                      color=["#0c92a4"] if len(p.columns)==1 else None)

def hero(row, origin):
    speed = row.get("target_aktual_kt", np.nan) if row is not None else np.nan
    date = fmt_date(row.timestamp) if row is not None else "Belum tersedia"
    speed_text = fmt_num(speed, 0) if pd.notna(speed) else "—"
    dir_text = direction(row)
    gust_text = gust(row)
    st.markdown(f'''<div class="wc-hero"><div class="wc-hero-inner">
      <div class="wc-archive">ARSIP PENELITIAN · BUKAN REAL-TIME</div>
      <div class="wc-location">✈ &nbsp;Bandara Internasional Juanda · WARR</div>
      <h2>Prakiraan angin hingga dua jam ke depan</h2>
      <p>Informasi pengamatan dan perkiraan kecepatan angin berdasarkan model prediksi jangka pendek.</p>
      <div class="wc-hero-metrics">
        <div class="wc-hero-stat"><label>Kecepatan angin teramati</label><strong>{escape(speed_text)}</strong> &nbsp;knot<small>{escape(date)}</small></div>
        <div class="wc-hero-stat"><label>Arah angin</label><strong class="wc-sm">{escape(dir_text)}</strong><small>Arah asal angin</small></div>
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
        st.caption(f"Perkiraan dari {fmt_date(origin)} · Model {model} · Satuan knot")
        forecast_cards(f)
        with st.container(border=True):
            st.subheader("Tren kecepatan angin")
            plot_forecast(f, data, origin)
            st.caption("Grafik memperlihatkan pengamatan 24 jam sebelum waktu prediksi (jika tersedia) dan perkiraan dua jam berikutnya.")
    else:
        st.info("Prakiraan belum bisa ditampilkan. Data hasil penelitian sedang disiapkan.")
    st.markdown('<div class="wc-callout">Sumber arsip: METAR Juanda dari OGIMET, hasil pengolahan penelitian. Data ini bukan laporan cuaca hari ini dan bukan dasar keputusan operasional penerbangan.</div>', unsafe_allow_html=True)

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
        st.caption("Data METAR mentah belum dapat digunakan langsung. Format, normalisasi, dan urutan fitur harus sama dengan penelitian.")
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
    day=st.date_input("Tanggal pengamatan",dates[-1],min_value=dates[0],max_value=dates[-1],key="calc_day_"+digest)
    indices=[i for i in valid if df.timestamp.iloc[i].date()==day]
    if not indices:
        st.warning("Tidak ada pengamatan yang memenuhi syarat pada tanggal ini.")
        return
    i=st.selectbox("Waktu pengamatan",indices,index=len(indices)-1,format_func=lambda k:df.timestamp.iloc[k].strftime("%H:%M"))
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

def visualization():
    st.title("Visualisasi Data")
    st.caption("Jelajahi riwayat pengamatan dan prakiraan kecepatan angin.")
    mode=st.radio("Tampilan",["Riwayat angin","Prakiraan menurut tanggal","Hitung prediksi"],horizontal=True,key="visual_mode")
    if mode=="Riwayat angin":
        split=st.selectbox("Periode",["test","validation","train"],format_func=lambda x:{"test":"Pengujian","validation":"Validasi","train":"Pelatihan"}[x])
        df=data_file(split)
        if df is None or df.empty:
            st.info("Riwayat pengamatan untuk periode ini belum tersedia.");return
        lo,hi=df.timestamp.min().date(),df.timestamp.max().date()
        span=st.date_input("Rentang tanggal",(max(lo,hi-pd.Timedelta(days=7)),hi),min_value=lo,max_value=hi,key="obs_"+split)
        if len(span)!=2: return
        selected=df[(df.timestamp.dt.date>=span[0])&(df.timestamp.dt.date<=span[1])][["timestamp","target_aktual_kt"]]
        if selected.empty:st.info("Tidak ada pengamatan pada periode ini.");return
        observed=selected.target_aktual_kt.dropna()
        cols=st.columns(3)
        cols[0].metric("Rata-rata",fmt_num(observed.mean())+" kt")
        cols[1].metric("Tertinggi",fmt_num(observed.max())+" kt")
        cols[2].metric("Pengamatan tersedia",str(len(observed)))
        st.line_chart(selected.set_index("timestamp").rename(columns={"target_aktual_kt":"Kecepatan angin"}),color="#0d91a3",y_label="Kecepatan angin (knot)",x_label="Waktu pengamatan")
        table=selected.rename(columns={"timestamp":"Waktu","target_aktual_kt":"Kecepatan angin (knot)"})
        st.dataframe(table,hide_index=True,use_container_width=True)
        download(table,"riwayat_angin.csv","obsdl")
    elif mode=="Prakiraan menurut tanggal":
        model=locked_model()
        if not model: st.info("Model terpilih belum tersedia.");return
        st.caption("Model otomatis: "+model+". Hasil berasal dari arsip pengujian, bukan prakiraan saat ini.")
        df=forecast_history(model)
        final=forecast_frame(model)
        if df is None:
            if final is not None:
                forecast_cards(final);plot_forecast(final);forecast_table(final,"stored_final")
            else:st.info("Arsip prakiraan belum tersedia.")
            return
        complete=df.groupby("Waktu_Prediksi").Horizon_menit.agg(lambda x:len(x)==4 and set(x)==set(HORIZONS))
        origins=complete.index[complete]
        if final is not None:
            df=pd.concat([df,final],ignore_index=True).drop_duplicates(["Waktu_Prediksi","Horizon_menit"],keep="last")
            origins=origins.union(pd.DatetimeIndex(final.Waktu_Prediksi.unique()))
        if not len(origins): st.info("Belum ada prakiraan empat waktu yang lengkap.");return
        day=st.date_input("Tanggal pengamatan",origins[-1].date(),min_value=origins[0].date(),max_value=origins[-1].date(),key="archive_day")
        slots=[t for t in origins if t.date()==day]
        if not slots: st.info("Tidak ada prakiraan pada tanggal ini.");return
        origin=st.selectbox("Waktu pengamatan",slots,index=len(slots)-1,format_func=lambda t:t.strftime("%H:%M"))
        f=df[df.Waktu_Prediksi==origin].copy()
        f["Model"]=model
        forecast_cards(f)
        with st.container(border=True): plot_forecast(f,data_file(),origin)
        forecast_table(f,"stored_select")
    else:
        inference()

def indicators():
    st.title("Indikator Kondisi Angin")
    st.caption("Kategori informasi kecepatan angin berdasarkan rancangan penelitian.")
    model=locked_model(); f=forecast_frame(model)
    if f is not None:
        st.write("Prakiraan arsip dari **"+fmt_date(f.Waktu_Prediksi.iloc[0])+"**")
        forecast_cards(f)
    for name, bounds, color, message in [
        ("Normal","Kurang dari 15 knot","#10806a","Kecepatan angin berada dalam kategori normal. Tetap perhatikan pembaruan informasi cuaca."),
        ("Perlu perhatian","15 hingga kurang dari 25 knot","#9b6108","Perhatikan perubahan kondisi angin dan pantau informasi cuaca resmi."),
        ("Tinggi","25 knot atau lebih","#bb3546","Pantau peringatan cuaca resmi dan ikuti arahan otoritas setempat.")]:
        st.markdown(f'<div class="wc-rule" style="--accent:{color}"><b>{name} · {bounds}</b>{message}</div>',unsafe_allow_html=True)
    st.info("Kategori ini merupakan indikator penelitian, bukan klasifikasi risiko penerbangan atau instruksi keselamatan. Hasil prakiraan tidak boleh digunakan sebagai dasar tunggal keputusan operasional.")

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
    span=st.date_input("Rentang tanggal",(max(lo,hi-pd.Timedelta(days=14)),hi),min_value=lo,max_value=hi,key="his_dates_"+split)
    if len(span)!=2:return
    df=df[(df.Waktu_Target.dt.date>=span[0])&(df.Waktu_Target.dt.date<=span[1])]
    if df.empty:st.info("Tidak ada data untuk tanggal tersebut.");return
    actual=df.groupby("Waktu_Target").Aktual_kt.agg(["min","max"])
    if ((actual["max"]-actual["min"]).abs()>1e-5).any():
        st.error("Nilai pengamatan antar model tidak konsisten.");return
    p=df.pivot(index="Waktu_Target",columns="Model",values="Prediksi_kt")
    p.insert(0,"Pengamatan",actual["min"])
    st.line_chart(p,y_label="Kecepatan angin (knot)",x_label="Waktu pengamatan")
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
        st.write("Versi ini menggunakan arsip penelitian dan dapat menghitung perkiraan dari data yang sudah diproses. Pengambilan METAR terbaru dan penerapan preprocessing otomatis belum diaktifkan. Semua waktu mengikuti pencatatan dataset asli.")
        st.caption("WindCast adalah luaran penelitian, bukan layanan resmi meteorologi atau navigasi penerbangan.")
    else:
        page=st.selectbox("Bagian hasil penelitian",["Perbandingan model","Pengamatan vs prediksi","Konfigurasi & pelatihan","Analisis lanjutan"],key="research_page")
        {"Perbandingan model":comparison,"Pengamatan vs prediksi":historical,"Konfigurasi & pelatihan":configuration,"Analisis lanjutan":research_analysis}[page]()

with st.sidebar:
    st.markdown('<div class="wc-brand"><span class="wc-logo">≋</span><div><b>WindCast</b><small>WIND FORECAST</small></div></div>',unsafe_allow_html=True)
    pages={"Beranda":"⌂  Beranda","Visualisasi Data":"▥  Visualisasi Data","Indikator Kondisi Angin":"◉  Kondisi Angin","Tentang Sistem":"ⓘ  Tentang Sistem"}
    page=st.radio("Navigasi",tuple(pages),format_func=lambda x:pages[x],label_visibility="collapsed",key="navigation")
    st.divider()
    st.caption("ARSIP PENELITIAN")
    st.markdown("**Stasiun Juanda (WARR)**")
    st.caption("METAR · OGIMET")
    st.caption("Prakiraan jangka pendek • 30–120 menit")

try:
    {"Beranda":home,"Visualisasi Data":visualization,"Indikator Kondisi Angin":indicators,"Tentang Sistem":about}[page]()
except Exception as exc:
    st.error("Bagian ini belum dapat ditampilkan. Coba kembali ke Beranda atau periksa data yang tersedia.")
    with st.expander("Detail teknis"):st.code(str(exc))
