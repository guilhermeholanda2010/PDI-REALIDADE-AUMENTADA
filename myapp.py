import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
import os
import time

# --- IMPORTS INTERNOS ---
try:
    from impl.heatmaps import pos_from_heatmap
    from impl.losses import weighted_loss
    from impl.utils import ordered_corners
except ImportError:
    print("\n[ERRO CRÍTICO] Você não está executando o script da pasta 'deeparuco'.")
    print(
        "Certifique-se de que as pastas 'impl' e 'models' estão ao lado deste script.\n"
    )
    exit()

# =========================================
# CONFIGURAÇÕES DO USUÁRIO
# =========================================
USE_WEBCAM_ID = 0  # ID da câmera
MARKER_SIZE = 0.05  # Tamanho do marcador em metros (ex: 0.05 = 5cm)
MODEL_DIR = "./models"  # Pasta dos modelos IA
DETECTOR_MODEL = "det_luma_bn_s.pt"  # Modelo YOLO
REGRESSOR_MODEL = "reg_hmap_16.h5"  # Modelo Keras

# Caminhos dos Assets
IMAGE_OVERLAY_PATH = "examples/overlay.png"
OBJ_MODEL_PATH = "examples/Modelo.obj"

# =========================================
# FUNÇÕES AUXILIARES
# =========================================

# Função de normalização
norm = lambda x: (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-9)


def load_obj(path):
    """Carrega arquivos .obj simples (apenas vértices e faces)."""
    if not os.path.exists(path):
        return None, None
    print(f">>> [ASSET] Carregando modelo 3D: {path}")
    vertices, faces = [], []
    try:
        with open(path, "r") as f:
            for line in f:
                if line.startswith("v "):
                    vertices.append([float(x) for x in line.strip().split()[1:4]])
                elif line.startswith("f "):
                    face = [
                        int(vert.split("/")[0]) - 1 for vert in line.strip().split()[1:]
                    ]
                    faces.append(face)
        return np.array(vertices, dtype=np.float32), faces
    except Exception as e:
        print(f"[AVISO] Falha ao ler OBJ: {e}")
        return None, None


def create_icosahedron():
    """Cria um Icosaedro (20 lados) que parece uma 'esfera tech'."""
    t = (1.0 + 5.0**0.5) / 2.0
    verts = np.array(
        [
            [-1, t, 0],
            [1, t, 0],
            [-1, -t, 0],
            [1, -t, 0],
            [0, -1, t],
            [0, 1, t],
            [0, -1, -t],
            [0, 1, -t],
            [t, 0, -1],
            [t, 0, 1],
            [-t, 0, -1],
            [-t, 0, 1],
        ],
        dtype=np.float32,
    )
    verts /= np.linalg.norm(verts[0]) * 2.0  # Normaliza tamanho
    faces = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ]
    return verts, faces


def draw_obj_wireframe(img, verts, faces, rvec, tvec, cam_mat, dist, scale=MARKER_SIZE):
    """Desenha o objeto 3D em modo wireframe com linhas finas ciano."""
    if len(verts) == 0 or len(faces) == 0:
        return
    img_pts, _ = cv2.projectPoints(verts * scale, rvec, tvec, cam_mat, dist)
    img_pts = np.int32(img_pts).reshape(-1, 2)
    for face in faces:
        pts = np.array([img_pts[i] for i in face])
        cv2.polylines(
            img,
            [pts],
            isClosed=True,
            color=(255, 255, 0),
            thickness=1,
            lineType=cv2.LINE_AA,
        )


def overlay_image(background, overlay_img, marker_pts_2d):
    """Cola uma imagem 2D sobre a área do marcador."""
    if overlay_img is None:
        return background
    h_bg, w_bg = background.shape[:2]
    h_ov, w_ov = overlay_img.shape[:2]
    pts_src = np.float32([[w_ov, 0], [w_ov, h_ov], [0, h_ov], [0, 0]])
    pts_dst = np.float32(marker_pts_2d)
    matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)
    warped = cv2.warpPerspective(overlay_img, matrix, (w_bg, h_bg))
    mask = np.zeros((h_bg, w_bg), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.int32(pts_dst), (255, 255, 255), cv2.LINE_AA)
    mask_inv = cv2.bitwise_not(mask)
    bg_masked = cv2.bitwise_and(background, background, mask=mask_inv)
    ov_masked = cv2.bitwise_and(warped, warped, mask=mask)
    return cv2.add(bg_masked, ov_masked)


# =========================================
# PREPARAÇÃO INICIAL
# =========================================

# Definição 3D do marcador (Eixo Z saindo do papel)
OBJ_POINTS = np.float32(
    [
        [-MARKER_SIZE / 2, -MARKER_SIZE / 2, 0],
        [MARKER_SIZE / 2, -MARKER_SIZE / 2, 0],
        [MARKER_SIZE / 2, MARKER_SIZE / 2, 0],
        [-MARKER_SIZE / 2, MARKER_SIZE / 2, 0],
    ]
)

# Carrega assets
overlay_pic = cv2.imread(IMAGE_OVERLAY_PATH)
obj_verts, obj_faces = load_obj(OBJ_MODEL_PATH)
if obj_verts is None:
    obj_verts, obj_faces = create_icosahedron()

# Carrega modelos IA
print(">>> [INIT] Carregando modelos DeepArUco++...")
detector = YOLO(os.path.join(MODEL_DIR, DETECTOR_MODEL))
try:
    import tf_keras

    regressor = tf_keras.models.load_model(
        os.path.join(MODEL_DIR, REGRESSOR_MODEL),
        custom_objects={"weighted_loss": weighted_loss},
        compile=False,
    )
except (ImportError, Exception):
    regressor = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, REGRESSOR_MODEL),
        custom_objects={"weighted_loss": weighted_loss},
        compile=False,
    )


@tf.function(reduce_retracing=True)
def refine_corners_tf(crops):
    return regressor(crops)


# Parâmetros do detector de blobs
blob_params = cv2.SimpleBlobDetector_Params()
blob_params.filterByArea = True
blob_params.minArea = 75 * 0.5
blob_params.maxArea = 75 * 1.5
kp_detector = cv2.SimpleBlobDetector_create(blob_params)

# =========================================
# LOOP PRINCIPAL (WEBCAM)
# =========================================
print(">>> [INIT] Iniciando webcam...")
cap = cv2.VideoCapture(USE_WEBCAM_ID)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

ret, frame = cap.read()
if not ret:
    print("[ERRO] Não foi possível acessar a webcam.")
    exit()

# Matriz de câmera (Aproximação)
h_img, w_img = frame.shape[:2]
CAM_MAT = np.array(
    [[w_img, 0, w_img / 2.0], [0, w_img, h_img / 2.0], [0, 0, 1]], dtype="double"
)
DIST_COEFFS = np.zeros((4, 1))

MODES = ["AXIS", "IMAGE", "OBJ_3D"]
mode_idx = 0

print("\n========================================")
print("   DeepArUco++ Ultimate AR Viewer")
print("========================================")
print(" [CONTROLES]")
print(" 'm' : Trocar Modo (Eixos -> Imagem -> 3D)")
print(" 'q' : Sair")
print("========================================\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    start_time = time.time()
    current_mode = MODES[mode_idx]

    # --- 1. DETECÇÃO (YOLO) ---
    results = detector(frame, verbose=False, iou=0.5, conf=0.4)
    crops, boxes = [], []

    if results and len(results[0].boxes) > 0:
        for det in results[0].boxes:
            box = det.xyxy.cpu().numpy()[0]
            bw, bh = box[2] - box[0], box[3] - box[1]
            x1 = int(max(box[0] - 0.15 * bw, 0))
            y1 = int(max(box[1] - 0.15 * bh, 0))
            x2 = int(min(box[2] + 0.15 * bw, w_img - 1))
            y2 = int(min(box[3] + 0.15 * bh, h_img - 1))

            boxes.append([x1, y1, x2, y2])
            crop = cv2.resize(frame[y1:y2, x1:x2], (64, 64))
            crops.append(norm(crop))

        # --- 2. REFINAMENTO (DEEPARUCO) ---
        if len(crops) > 0:
            preds = refine_corners_tf(np.array(crops, dtype=np.float32)).numpy()

            for i, pred in enumerate(preds):
                kpts = pos_from_heatmap(pred, kp_detector)
                cs = [(pt[0], pt[1]) for pt in zip(*kpts)]

                if len(cs) == 4:
                    cs_ord = ordered_corners([c[0] for c in cs], [c[1] for c in cs])
                    box = boxes[i]
                    bw, bh = box[2] - box[0], box[3] - box[1]

                    img_pts_2d = []
                    for j in range(0, 8, 2):
                        real_x = box[0] + cs_ord[j] * bw
                        real_y = box[1] + cs_ord[j + 1] * bh
                        img_pts_2d.append([real_x, real_y])

                    # --- 3. RENDERIZAÇÃO AR ---
                    if current_mode == "IMAGE":
                        frame = overlay_image(frame, overlay_pic, img_pts_2d)
                    else:
                        success, rvec, tvec = cv2.solvePnP(
                            OBJ_POINTS,
                            np.array(img_pts_2d, dtype=np.float32),
                            CAM_MAT,
                            DIST_COEFFS,
                        )
                        if success:
                            if current_mode == "AXIS":
                                cv2.drawFrameAxes(
                                    frame,
                                    CAM_MAT,
                                    DIST_COEFFS,
                                    rvec,
                                    tvec,
                                    MARKER_SIZE,
                                    thickness=3,
                                )
                            elif current_mode == "OBJ_3D":
                                draw_obj_wireframe(
                                    frame,
                                    obj_verts,
                                    obj_faces,
                                    rvec,
                                    tvec,
                                    CAM_MAT,
                                    DIST_COEFFS,
                                )

    fps = 1.0 / (time.time() - start_time)
    cv2.putText(
        frame,
        f"MODE: {current_mode}  |  FPS: {fps:.0f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    cv2.imshow("DeepArUco++ AR", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("m"):
        mode_idx = (mode_idx + 1) % len(MODES)
        print(f">>> Modo trocado para: {MODES[mode_idx]}")

cap.release()
cv2.destroyAllWindows()
