import argparse
import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO

# No início do arquivo
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1" # Garante que o TF tente usar o legado internamente

# Imports internos do DeepArUco (certifique-se de estar na raiz do repo)
from impl.aruco import find_id
from impl.heatmaps import pos_from_heatmap
from impl.losses import weighted_loss
from impl.utils import marker_from_corners, ordered_corners

# --- CONFIGURAÇÕES DE AR ---
MARKER_SIZE = 0.05  # Tamanho do marcador em metros (ex: 5cm)
OBJ_POINTS = np.array([
    [-MARKER_SIZE/2, MARKER_SIZE/2, 0],   # Top-Left
    [MARKER_SIZE/2, MARKER_SIZE/2, 0],    # Top-Right
    [MARKER_SIZE/2, -MARKER_SIZE/2, 0],   # Bottom-Right
    [-MARKER_SIZE/2, -MARKER_SIZE/2, 0]   # Bottom-Left
], dtype=np.float32)

# Normalização auxiliar
norm = lambda x: (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-9)

def get_camera_matrix(img_shape):
    """Gera uma matriz de câmera estimada baseada no tamanho da imagem."""
    h, w = img_shape[:2]
    focal_length = w  # Aproximação comum se não houver calibração real
    center = (w / 2.0, h / 2.0)
    camera_matrix = np.array(
        [[focal_length, 0, center[0]],
         [0, focal_length, center[1]],
         [0, 0, 1]], dtype="double"
    )
    dist_coeffs = np.zeros((4, 1)) # Assume sem distorção
    return camera_matrix, dist_coeffs

def main():
    parser = argparse.ArgumentParser(description="DeepArUco AR Demo")
    parser.add_argument("pic_path", nargs='?', default="examples/flyingaruco_1.jpg", help="Caminho da imagem de entrada")
    parser.add_argument("out_path", nargs='?', default="examples/flyingaruco_1_saida.jpg", help="Caminho para salvar a imagem com AR")
    parser.add_argument("-d", "--detector", default="det_luma_bnc_s", help="Modelo YOLO detector")
    parser.add_argument("-r", "--regressor", default="reg_hmap_16", help="Modelo Keras regressor (.h5)")
    args = parser.parse_args()

    MODEL_DIR = "./models"

    print(">>> Carregando modelos DeepArUco++...")
    # 1. Carrega Detector (YOLO)
    detector = YOLO(f"{MODEL_DIR}/{args.detector}.pt")

    # 2. Carrega Regressor e Decoder (Keras/TF)
    try:
        import tf_keras
        regressor = tf_keras.models.load_model(
            f"{MODEL_DIR}/{args.regressor}.h5",
            custom_objects={"weighted_loss": weighted_loss},
        )
    except ImportError:
        regressor = tf.keras.models.load_model(
            f"{MODEL_DIR}/{args.regressor}.h5",
            custom_objects={"weighted_loss": weighted_loss},
        )

    # Funções otimizadas do TF
    @tf.function(reduce_retracing=True)
    def refine_corners(crops): return regressor(crops)

    # --- PIPELINE DE PROCESSAMENTO ---
    print(f">>> Processando imagem: {args.pic_path}")
    pic = cv2.imread(args.pic_path)
    if pic is None:
        print("ERRO: Não foi possível abrir a imagem.")
        return

    # Estima a câmera para esta imagem específica
    cam_mat, dist_coeffs = get_camera_matrix(pic.shape)

    # 1. Detecção Grossa (YOLO)
    detections = detector(pic, verbose=False, iou=0.5, conf=0.3)[0].cpu().boxes
    if not len(detections):
        print("Nenhum marcador detectado pelo YOLO.")
        return
    print(f"MSG: {len(detections)} candidatos detectados.")

    # 2. Prepara recortes para refinamento
    xyxy = []
    for det in detections:
        box = det.xyxy.cpu().numpy()[0]
        # Expande um pouco a bbox (20%)
        w, h = box[2]-box[0], box[3]-box[1]
        x1 = int(max(box[0] - 0.2 * w, 0))
        y1 = int(max(box[1] - 0.2 * h, 0))
        x2 = int(min(box[2] + 0.2 * w, pic.shape[1]-1))
        y2 = int(min(box[3] + 0.2 * h, pic.shape[0]-1))
        xyxy.append([x1, y1, x2, y2])

    crops_ori = [cv2.resize(pic[det[1]:det[3], det[0]:det[2]], (64, 64)) for det in xyxy]
    crops = np.array([norm(crop) for crop in crops_ori])

    # 3. Refinamento de Cantos (DeepArUco .h5)
    corners_pred = refine_corners(crops).numpy()

    # Processa heatmaps se necessário (depende do modelo regressor usado)
    if "hmap" in args.regressor:
        kp_params = cv2.SimpleBlobDetector_Params()
        kp_params.filterByArea = True
        kp_params.minArea = 75 * 0.8 # Ajuste se necessário
        kp_params.maxArea = 75 * 1.2
        kp_detector = cv2.SimpleBlobDetector_create(kp_params)
        
        corners_all = []
        valid_indices = []
        for i, pred in enumerate(corners_pred):
            # Extrai (x,y) do heatmap
            kpts = pos_from_heatmap(pred, kp_detector)
            cs = [(x,y) for x,y in zip(*kpts)]
            if len(cs) == 4:
                corners_all.append(ordered_corners([c[0] for c in cs], [c[1] for c in cs]))
                valid_indices.append(i)
        
        if not valid_indices:
             print("Nenhum marcador passou no refinamento de cantos.")
             return

        # Filtra apenas os válidos
        xyxy = [xyxy[i] for i in valid_indices]
        corners_final = corners_all
    else:
        # Se for regressor direto de coordenadas (não heatmap)
        corners_final = []
        for i, pred in enumerate(corners_pred):
             cs = [(pred[j], pred[j+1]) for j in range(0, 8, 2)]
             corners_final.append(ordered_corners([c[0] for c in cs], [c[1] for c in cs]))

    print(f"MSG: {len(corners_final)} marcadores confirmados para AR.")

    # --- FASE DE REALIDADE AUMENTADA ---
    for i, (cs_norm, det_box) in enumerate(zip(corners_final, xyxy)):
        box_w = det_box[2] - det_box[0]
        box_h = det_box[3] - det_box[1]

        # CORREÇÃO: Garante que cs_norm seja uma lista de pares (x,y)
        cs_norm_np = np.array(cs_norm).flatten() # Garante que é 1D primeiro
        if len(cs_norm_np) >= 8:
             # Pega os pares: (0,1), (2,3), (4,5), (6,7)
             cs_pairs = [(cs_norm_np[k], cs_norm_np[k+1]) for k in range(0, 8, 2)]
        else:
             print(f"  -> Marcador {i}: Formato de cantos inesperado. Pulando.")
             continue

        img_points = []
        for j in range(4):
            # Agora usamos cs_pairs que garantimos ser uma lista de tuplas
            real_x = det_box[0] + cs_pairs[j][0] * box_w
            real_y = det_box[1] + cs_pairs[j][1] * box_h
            img_points.append([real_x, real_y])
        
        # ... resto do loop (solvePnP, drawFrameAxes, etc)
        
        img_points_np = np.array(img_points, dtype=np.float32)

        # Resolve Pose 3D
        success, rvec, tvec = cv2.solvePnP(OBJ_POINTS, img_points_np, cam_mat, dist_coeffs)

        if success:
            # DESENHA O 3D! (Tripé de eixos)
            cv2.drawFrameAxes(pic, cam_mat, dist_coeffs, rvec, tvec, MARKER_SIZE * 1.5, thickness=3)
            print(f"  -> Marcador {i}: Pose 3D calculada com sucesso.")
        else:
            print(f"  -> Marcador {i}: Falha no solvePnP.")

    # Salva resultado final
    cv2.imwrite(args.out_path, pic)
    print(f">>> Concluído! Imagem salva em: {args.out_path}")

if __name__ == "__main__":
    main()