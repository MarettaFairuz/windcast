from pathlib import Path
from io import BytesIO
import hashlib
import pandas as pd
import streamlit as st
from engine import MODELS,HORIZONS,read_contract,read_json,ready_windows,make_window,predict

ROOT=Path(__file__).resolve().parent
A=ROOT/"artifacts"
R=A/"results"
st.set_page_config(page_title="WindCast — Prediksi Angin",page_icon="🌬️",layout="wide")
st.markdown("""<style>
.block-container {max-width:1350px;padding-top:2rem}
[data-testid="stMetric"] {background:#edf5f6;border:1px solid #d6e6e9;border-radius:12px;padding:16px}
[data-testid="stMetricValue"] {color:#006d80}
h1,h2 {letter-spacing:-.025em}
</style>""",unsafe_allow_html=True)

def get_csv(path):
    path=Path(path)
    if not path.is_file():
        st.info(f"File belum tersedia: {path.name}")
        return None
    return pd.read_csv(path)

def download(df,name,key):
    st.download_button("Unduh CSV",df.to_csv(index=False).encode("utf-8"),name,"text/csv",key=key)

def table_file(name,label):
    df=get_csv(R/name)
    if df is not None:
        st.subheader(label)
        st.dataframe(df,hide_index=True,use_container_width=True)
        download(df,name,"table_"+name)

def show_forecast(frame,model,key="archived"):
    df=frame.sort_values(["Model","Horizon_menit"]).copy()
    one=df[df["Model"]==model].sort_values("Horizon_menit")
    if len(one)!=4 or set(one["Horizon_menit"])!=set(HORIZONS):
        st.error("Empat horizon untuk model ini belum lengkap."); return
    st.caption("Waktu origin: "+str(one["Waktu_Prediksi"].iloc[0])+" | Satuan: knot")
    for col,(_,r) in zip(st.columns(4),one.iterrows()):
        col.metric(f"+{int(r.Horizon_menit)} menit",f"{r.Prediksi_kt:.3f} kt")
    chart=df.pivot(index="Horizon_menit",columns="Model",values="Prediksi_kt").sort_index()
    st.line_chart(chart,x_label="Horizon (menit)",y_label="Kecepatan angin (knot)")
    st.dataframe(df,hide_index=True,use_container_width=True)
    download(df,"prediksi_angin.csv","forecast_download_"+key)

def home():
    st.header("Ringkasan hasil penelitian")
    summary=get_csv(R/"ringkasan_validation.csv")
    testing=get_csv(R/"ringkasan_testing.csv")
    if summary is None or testing is None:
        st.warning("Belum ada hasil penelitian final. Buat WINDCAST_ARTIFACTS_8_MODEL.zip melalui notebook evaluasi, lalu ekstrak ke folder aplikasi.")
        return
    locked=read_json(R/"locked_experiment.json")
    selected=locked["Selected_Model"]
    selected_v=summary[summary.Model==selected].iloc[0]
    selected_t=testing[testing.Model==selected].iloc[0]
    c=st.columns(4)
    c[0].metric("Model dievaluasi",len(summary))
    c[1].metric("Model terpilih (validation)",selected)
    c[2].metric("Mean RMSE validation",f"{selected_v.Mean_RMSE:.3f} kt")
    c[3].metric("Mean RMSE testing model terpilih",f"{selected_t.Mean_RMSE:.3f} kt")
    st.caption("Model dipilih berdasarkan mean RMSE validation; testing hanya untuk evaluasi independen.")
    a,b=st.tabs(["Validation","Testing"])
    with a:
        st.bar_chart(summary.set_index("Model")["Mean_RMSE"],y_label="Mean RMSE (knot)")
        st.dataframe(summary,hide_index=True,use_container_width=True)
    with b:
        st.bar_chart(testing.set_index("Model")["Mean_RMSE"],y_label="Mean RMSE (knot)")
        st.dataframe(testing,hide_index=True,use_container_width=True)
    st.subheader("Prediksi kecepatan angin terakhir dari notebook")
    f=get_csv(R/"forecasting_seluruh_model.csv")
    if f is not None: show_forecast(f,selected)

def comparison():
    st.header("Perbandingan performa model")
    split=st.radio("Dataset",["Validation","Testing"],horizontal=True).lower()
    df=get_csv(R/f"evaluasi_{split}.csv")
    if df is None:return
    model=st.multiselect("Model",MODELS,default=list(MODELS))
    metric=st.radio("Metrik",["RMSE","MAE","R2"],horizontal=True)
    df=df[df.Model.isin(model)]
    if df.empty: st.info("Pilih minimal satu model.");return
    p=df.pivot(index="Horizon_menit",columns="Model",values=metric).sort_index()
    st.line_chart(p,x_label="Horizon (menit)",y_label=metric+(" (knot)" if metric!="R2" else ""))
    st.dataframe(p.T.assign(Mean=p.mean(axis=0)).reset_index(),hide_index=True,use_container_width=True)
    st.dataframe(df,hide_index=True,use_container_width=True)
    download(df,f"evaluasi_{split}.csv","evaluation")
    table_file(f"ringkasan_{split}.csv","Ringkasan rata-rata empat horizon")

def historical():
    st.header("Aktual dan prediksi")
    split=st.radio("Subset",["Validation","Testing","Training (subset visualisasi notebook)"],horizontal=True)
    models=st.multiselect("Model yang ditampilkan",MODELS,default=["LSTM","GA-BiLSTM","VMD-GA-BiLSTM"])
    h=st.selectbox("Horizon",HORIZONS,format_func=lambda x:f"{x} menit")
    if not models:return
    frames=[]
    for m in models:
        path=A/"models"/m/"prediksi_validation.csv" if split=="Validation" else R/(f"prediksi_testing_{m}.csv" if split=="Testing" else f"prediksi_training_subset_{m}.csv")
        df=get_csv(path)
        if df is not None:
            df["Model"]=m
            df["Waktu_Target"]=pd.to_datetime(df["Waktu_Target"],errors="raise")
            frames.append(df[df.Horizon_menit==h])
    if not frames:return
    df=pd.concat(frames,ignore_index=True)
    date_min,date_max=df.Waktu_Target.min().date(),df.Waktu_Target.max().date()
    date_range=st.date_input("Rentang waktu",(max(date_min,date_max-pd.Timedelta(days=14)),date_max),min_value=date_min,max_value=date_max)
    if not isinstance(date_range,(tuple,list)) or len(date_range)!=2:return
    df=df[(df.Waktu_Target.dt.date>=date_range[0])&(df.Waktu_Target.dt.date<=date_range[1])]
    if df.empty:st.info("Tidak ada sampel pada rentang tersebut.");return
    actual=df.groupby("Waktu_Target").Aktual_kt.agg(["min","max"])
    if ((actual["max"]-actual["min"]).abs()>1e-5).any():
        st.error("Nilai aktual antar model tidak konsisten.");return
    p=df.pivot(index="Waktu_Target",columns="Model",values="Prediksi_kt")
    p.insert(0,"Aktual",actual["min"])
    st.line_chart(p,y_label="Kecepatan angin (knot)")
    st.dataframe(df,hide_index=True,use_container_width=True)
    download(df,"aktual_prediksi.csv","historical")

@st.cache_data
def prepare_data(blob, meta):
    return ready_windows(pd.read_csv(BytesIO(blob)),meta)

def live():
    st.header("Prediksi kecepatan angin")
    tab1,tab2=st.tabs(["Hasil forecasting notebook","Jalankan inferensi"])
    with tab1:
        f=get_csv(R/"forecasting_seluruh_model.csv")
        if f is not None:
            m=st.selectbox("Model",MODELS,key="archived_model")
            sel=st.checkbox("Bandingkan semua model",value=False)
            show_forecast(f if sel else f[f.Model==m],m)
    with tab2:
        try: meta,lock,_=read_contract(A)
        except Exception as e: st.warning("Artefak inferensi belum siap: "+str(e));return
        st.caption("Gunakan data yang sudah melalui preprocessing penelitian (Z-Score dan urutan 25 fitur yang sama). Data mentah belum didukung.")
        choices=sorted((A/"data").glob("*_scaled.csv"))
        mode=st.radio("Sumber data",["Data penelitian","Unggah CSV hasil preprocessing"],horizontal=True)
        blob=None
        if mode=="Data penelitian":
            if choices:
                path=st.selectbox("Data",choices,format_func=lambda p:p.name,index=next((i for i,p in enumerate(choices) if p.name=="test_scaled.csv"),0))
                blob=path.read_bytes()
            else:st.warning("Data penelitian belum tersedia.")
        else:
            uploaded=st.file_uploader("CSV sesuai format *_scaled.csv",type=["csv"])
            if uploaded is not None:blob=uploaded.getvalue()
        if blob is None:return
        try: df,x,valid=prepare_data(blob,meta)
        except Exception as e:st.error(str(e));return
        if not valid:st.error("Tidak ada jendela 48 pengamatan yang memenuhi audit waktu, gap, dan ketersediaan data.");return
        dates=sorted({df.timestamp.iloc[i].date() for i in valid})
        day=st.date_input("Tanggal origin",dates[-1],min_value=dates[0],max_value=dates[-1],key="origin_date_"+hashlib.sha256(blob).hexdigest())
        indices=[i for i in valid if df.timestamp.iloc[i].date()==day]
        if not indices:st.warning("Tidak ada jendela valid pada tanggal ini.");return
        i=st.selectbox("Jam origin",indices,index=len(indices)-1,format_func=lambda k:df.timestamp.iloc[k].strftime("%H:%M"))
        when=df.timestamp.iloc[i]
        model=st.selectbox("Model",MODELS,index=MODELS.index(lock["Selected_Model"]),key="live_model")
        all_models=st.checkbox("Prediksi semua model sekaligus",value=False)
        models=list(MODELS) if all_models else [model]
        st.write(f"Input historis: {df.timestamp.iloc[i-47]} sampai {when} (48 pengamatan setiap 30 menit)")
        st.caption("GA tidak diulang; model memuat bobot final. VMD dijalankan pada jendela historis hanya untuk model VMD.")
        sig=(hashlib.sha256(blob).hexdigest(),str(when),tuple(models))
        if st.button("Jalankan prediksi",type="primary"):
            st.session_state.pop("live_results",None)
            try:
                with st.spinner("Memuat model dan melakukan prediksi..."):
                    res=predict(A,make_window(x,i),when,models)
                st.session_state["live_results"]=(sig,res)
            except Exception as e:st.error(f"Inferensi gagal: {e}")
        stored=st.session_state.get("live_results")
        if stored and stored[0]==sig:
            show_forecast(stored[1],model,"live")

def configuration():
    st.header("Konfigurasi dan pelatihan model")
    m=st.selectbox("Model",MODELS)
    p=A/"models"/m
    if not (p/"model_config.json").is_file():st.info("Konfigurasi model belum diekspor.");return
    cfg=read_json(p/"model_config.json")
    st.dataframe(pd.DataFrame([(k,str(v)) for k,v in cfg.items()],columns=["Parameter","Nilai"]),hide_index=True,use_container_width=True)
    if m.startswith("VMD-"):
        st.subheader("Konfigurasi VMD")
        st.json(read_json(A/"vmd_config.json")["config"],expanded=True)
    hist=get_csv(p/"training_history.csv")
    if hist is not None:
        st.subheader("Training dan validation loss")
        cols=[k for k in ("loss","val_loss") if k in hist]
        if cols:
            st.line_chart(hist.set_index("Epoch")[cols] if "Epoch" in hist else hist[cols],y_label="Loss")
        st.dataframe(hist,hide_index=True,use_container_width=True)
    if "GA-" in m:
        st.subheader("Optimasi GA")
        info=read_json(p/"informasi_eksperimen.json")
        st.json(info.get("GA_Config",{}),expanded=False)
        if (p/"best_kandidat.json").exists():st.json(read_json(p/"best_kandidat.json"),expanded=False)
        for img in ("konvergensi_ga.png","konvergensi_rmse.png"):
            if (p/img).is_file():st.image(str(p/img),caption=img,use_container_width=True)
        if (p/"riwayat_generasi.csv").is_file():st.dataframe(pd.read_csv(p/"riwayat_generasi.csv"),hide_index=True,use_container_width=True)

def analysis():
    st.header("Analisis penelitian")
    mapping={"Generalisasi":"analisis_generalisasi.csv","Ablation study":"ablation_analysis.csv",
        "Karakteristik pelatihan":"karakteristik_training.csv","Indikasi overfitting":"analisis_indikasi_overfitting.csv",
        "Distribusi data":"statistik_distribusi_dataset.csv","Korelasi IMF":"analisis_korelasi_imf.csv",
        "Kontribusi VMD-BiLSTM":"analisis_kontribusi_vmd_bilstm.csv"}
    item=st.selectbox("Analisis",list(mapping))
    table_file(mapping[item],item)
    with st.expander("Grafik dan visualisasi hasil notebook"):
        images=sorted(R.glob("*.png"))
        if images:
            f=st.selectbox("Pilih grafik",images,format_func=lambda p:p.name)
            st.image(str(f),use_container_width=True)
    with st.expander("Hasil khusus setiap skenario"):
        sid=st.selectbox("Skenario",["1","2","3A","3B","4A","4B"],format_func=lambda k:"Skenario "+k)
        paths=sorted(p for p in (A/"scenarios"/sid).glob("*") if p.suffix in (".csv",".png",".json"))
        if paths:
            file=st.selectbox("File hasil skenario",paths,format_func=lambda p:p.name)
            if file.suffix==".png":st.image(str(file),use_container_width=True)
            elif file.suffix==".csv":
                data=pd.read_csv(file)
                st.dataframe(data,hide_index=True,use_container_width=True)
                download(data,file.name,"scenario_file")
            else:st.json(read_json(file))
        else:st.info("Hasil khusus skenario belum tersedia.")
    with st.expander("Audit eksperimen"):
        for p in sorted(R.glob("audit*.csv")):
            st.write(p.name)
            st.dataframe(pd.read_csv(p),hide_index=True,use_container_width=True)

with st.sidebar:
    st.title("🌬️ WindCast")
    st.caption("Peramalan kecepatan angin jangka pendek")
    page=st.radio("Menu",["Dashboard","Prediksi","Perbandingan model","Aktual vs prediksi","Konfigurasi model","Analisis penelitian"],label_visibility="collapsed")
    st.divider()
    if (R/"locked_experiment.json").is_file():st.success("Paket hasil final tersedia")
    else:st.warning("Menunggu paket hasil Kaggle")
    st.caption("8 model · 4 horizon · knot")
st.title("Sistem Prediksi Kecepatan Angin")
pages={"Dashboard":home,"Prediksi":live,"Perbandingan model":comparison,"Aktual vs prediksi":historical,"Konfigurasi model":configuration,"Analisis penelitian":analysis}
try: pages[page]()
except Exception as exc: st.error(f"Halaman tidak dapat dibuka: {exc}")
