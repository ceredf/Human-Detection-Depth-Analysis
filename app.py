import streamlit as st
from ultralytics import YOLO
import tempfile
import cv2
import numpy as np
import pandas as pd
import os

# --- CONFIGURAZIONE UI ---
st.set_page_config(page_title="Analisi Movimento Field Project", layout="centered")
st.title("🏃‍♂️ Analisi Pose: Camminata vs Statico")
st.markdown("Versione ottimizzata: Tracking 2D (X, Y)")

@st.cache_resource
def load_yolo():
    # Carica il modello pose originale (molto leggero)
    return YOLO('yolov8n-pose.pt')

model = load_yolo()

# Sidebar per la taratura
st.sidebar.header("Parametri di Analisi")
sensibilita = st.sidebar.slider("Soglia Movimento Gambe", 1, 50, 15)
conf_min = st.sidebar.slider("Confidenza Modello", 0.1, 1.0, 0.5)

uploaded_file = st.file_uploader("Carica il video del tuo progetto", type=["mp4", "mov", "avi"])

if uploaded_file is not None:
    # Salvataggio temporaneo del file caricato
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    
    cap = cv2.VideoCapture(tfile.name)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    
    # Preparazione file di output video
    output_path = "video_elaborato.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Memoria per i dati
    csv_logs = []
    track_history = {}
    frame_idx = 0
    
    # Segnaposto per l'interfaccia
    st_frame = st.empty()
    progress_bar = st.progress(0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_idx += 1
        
        # Esegui il tracking con YOLO Pose
        results = model.track(frame, persist=True, conf=conf_min, classes=[0], verbose=False)
        
        annotated_frame = frame.copy()
        
        if results[0].boxes.id is not None and results[0].keypoints is not None:
            ids = results[0].boxes.id.int().cpu().tolist()
            kpts = results[0].keypoints.xyn.cpu().numpy() # Coordinate normalizzate (0-1)
            
            # Disegna lo scheletro originale di YOLO
            annotated_frame = results[0].plot()

            for i, track_id in enumerate(ids):
                # Indici COCO: 15=Caviglia Sinistra, 16=Caviglia Destra
                # Creiamo un vettore unico per le gambe
                current_legs = np.concatenate([kpts[i][15], kpts[i][16]])

                if track_id in track_history:
                    # Calcolo distanza euclidea del movimento tra i frame
                    mov_xy = np.linalg.norm(current_legs - track_history[track_id]) * 1000
                    
                    # Logica Stato
                    if mov_xy > sensibilita:
                        stato = "CAMMINA"
                        color = (0, 255, 0) # Verde
                    else:
                        stato = "FERMO"
                        color = (0, 0, 255) # Rosso

                    # Scriviamo il tag sopra la testa (punto 0 è il naso)
                    naso = kpts[i][0]
                    if naso[0] != 0:
                        pos_x = int(naso[0] * frame.shape[1])
                        pos_y = int(naso[1] * frame.shape[0]) - 20
                        cv2.putText(annotated_frame, f"ID:{track_id} {stato}", (pos_x, pos_y), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    
                    # Salva i dati per il CSV
                    csv_logs.append({
                        "frame": frame_idx,
                        "track_id": track_id,
                        "movimento": round(mov_xy, 2),
                        "stato": stato
                    })
                
                # Aggiorna la memoria delle posizioni
                track_history[track_id] = current_legs

        # Scrittura frame nel file video e aggiornamento interfaccia
        out_video.write(annotated_frame)
        st_frame.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))
        
        if total_frames > 0:
            progress_bar.progress(frame_idx / total_frames)

    cap.release()
    out_video.release()
    st.success("Analisi completata!")

    # --- AREA DOWNLOAD ---
    st.divider()
    col_dl1, col_dl2 = st.columns(2)
    
    with col_dl1:
        if csv_logs:
            df = pd.DataFrame(csv_logs)
            st.download_button(
                label="📊 Scarica Report Movimenti (CSV)",
                data=df.to_csv(index=False).encode('utf-8'),
                file_name="report_movimento.csv",
                mime="text/csv"
            )
            st.dataframe(df.head())

    with col_dl2:
        if os.path.exists(output_path):
            with open(output_path, "rb") as f:
                st.download_button(
                    label="🎥 Scarica Video Elaborato (MP4)",
                    data=f,
                    file_name="video_output.mp4",
                    mime="video/mp4"
                )