import cv2
from ultralytics import YOLO
import time

# --- CONFIGURAÇÃO ---
MODEL_PATH = 'models/det_luma_bnc_s.pt'

print("A carregar modelo...")
model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(0)

print("Aguarde 2 segundos... aponte a câmara para o marcador.")
time.sleep(2)

ret, frame = cap.read()
if ret:
    print("Frame capturado. A processar...")
    results = model.predict(frame, verbose=False)

    for i, result in enumerate(results):
        print(f"\n--- RESULTADO {i} ---")

        # 1. Verifica se detetou caixas (Bounding Boxes)
        if result.boxes is not None:
            print(f"Caixas detetadas: {len(result.boxes)}")
            print("Formato das caixas (xyxy):", result.boxes.xyxy.cpu().numpy())
        else:
            print("NENHUMA caixa detetada.")

        # 2. Verifica CRITICAMENTE se há keypoints (os cantos)
        if result.keypoints is not None:
            kpts = result.keypoints.xy.cpu().numpy()
            print(f"Keypoints encontrados: Sim!")
            print(f"Shape dos keypoints: {kpts.shape}")
            print("Valores dos keypoints:\n", kpts)
        else:
            print("\n[PROBLEMA AQUI] NENHUM Keypoint (canto) retornado pelo modelo.")
            print("Este modelo pode ter sido treinado apenas para detetar a caixa, não os cantos.")

cap.release()
print("\nDiagnóstico terminado.")
