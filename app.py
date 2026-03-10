from __future__ import annotations

from io import BytesIO

import numpy as np
import streamlit as st
from PIL import Image

from detector import detect_objects


def load_image(uploaded_file) -> np.ndarray:
    return np.array(Image.open(uploaded_file).convert("RGB"))


def to_png_bytes(image: np.ndarray) -> bytes:
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def main() -> None:
    st.set_page_config(
        page_title="YOLO Object Detection",
        page_icon="🎯",
        layout="wide",
    )

    st.title("YOLO Object Detection")
    st.caption(
        "Detection d'objets dans une image avec affichage des classes, probabilites et comptage."
    )

    uploaded_file = st.file_uploader(
        "Charge une image",
        type=["png", "jpg", "jpeg", "webp"],
    )

    with st.sidebar:
        st.header("Parametres")
        model_path = st.text_input("Modele YOLO", value="yolov8n.pt")
        confidence = st.slider("Seuil de confiance", 0.05, 0.95, 0.25, 0.05)
        iou_threshold = st.slider("Seuil IoU", 0.05, 0.95, 0.45, 0.05)
        run_detection = st.button("Lancer la detection", use_container_width=True)

    if uploaded_file is None:
        st.info(
            "Ajoute une image pour detecter des objets comme des personnes, voitures, chiens ou velos."
        )
        st.write("Conseil: place `yolov8n.pt` dans le dossier du projet pour un demarrage plus direct.")
        return

    source_image = load_image(uploaded_file)
    st.image(source_image, caption="Image source", use_container_width=True)

    if not run_detection:
        st.warning("Clique sur `Lancer la detection` pour executer YOLO.")
        return

    try:
        annotated_image, detections, counts = detect_objects(
            source_image,
            model_path=model_path,
            confidence=confidence,
            iou_threshold=iou_threshold,
        )
    except RuntimeError as exc:
        st.error(str(exc))
        return

    st.subheader("Image annotee")
    st.image(annotated_image, use_container_width=True)

    st.subheader("Comptage des objets")
    if counts:
        count_columns = st.columns(min(4, len(counts)))
        for index, (label, count) in enumerate(counts.items()):
            count_columns[index % len(count_columns)].metric(label, count)
    else:
        st.info("Aucun objet detecte avec les seuils actuels.")

    st.subheader("Details des detections")
    if detections:
        st.dataframe(
            [
                {
                    "objet": detection.label,
                    "probabilite": round(detection.confidence, 3),
                    "boite": f"({detection.x1}, {detection.y1}) -> ({detection.x2}, {detection.y2})",
                }
                for detection in detections
            ],
            use_container_width=True,
        )
    else:
        st.write("Aucune detection a afficher.")

    st.download_button(
        "Telecharger l'image annotee",
        data=to_png_bytes(annotated_image),
        file_name="detections-yolo.png",
        mime="image/png",
        use_container_width=True,
    )


if __name__ == "__main__":
    main()
