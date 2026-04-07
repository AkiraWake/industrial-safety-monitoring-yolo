import cv2
import os
import csv
import smtplib
import logging
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from ultralytics import YOLO

# CONFIGURAÇÕES — edite aqui antes de rodar

#Fonte de vídeo (0 = webcam, ou string RTSP)
VIDEO_SOURCE = 0

MODEL_PATH = "yolov8n.pt"

#Pastas de saída
OUTPUT_DIR   = "dataset/infractions"   # imagens de infrações (para CVAT)
LOG_DIR      = "logs"                  # CSV de ocorrências

# Configurações de e-mail
EMAIL_REMETENTE  = "TESTE@gmail.com"
EMAIL_SENHA      = os.getenv("EMAIL_SENHA")
EMAIL_DESTINATARIO = "TESTE01@gmail.com"
EMAIL_SMTP       = "smtp.gmail.com"
EMAIL_PORTA      = 587

# Cooldown entre e-mails (segundos) — evita spam
EMAIL_COOLDOWN_SEG = 300  

# Limiar de confiança mínimo para aceitar detecção
CONF_THRESHOLD = 0.40

# Limiar IoU para associar EPI a uma pessoa
IOU_THRESHOLD = 0.20

# Mostrar preview ao vivo
SHOW_PREVIEW = True


#MAPEAMENTO DE CLASSES DO MODELO Teuto

EPI_OK = {
    "hairnet", "mask", "boots", "coverall", "earmuff"
}
EPI_FALTANDO = {
    "no_hairnet", "no_mask", "no_boots", "no_coverall", "no_earmuff"
}
LABEL_CELULAR = {"cellphone", "cell phone"}

# Nomes amigáveis para o relatório/e-mail
LABEL_PT = {
    "hairnet":      "Touca",
    "no_hairnet":   "Touca (ausente)",
    "mask":         "Máscara",
    "no_mask":      "Máscara (ausente)",
    "boots":        "Bota",
    "no_boots":     "Bota (ausente)",
    "coverall":     "Macacão",
    "no_coverall":  "Macacão (ausente)",
    "earmuff":      "Protetor auricular",
    "no_earmuff":   "Protetor auricular (ausente)",
    "cellphone":    "Celular",
    "person":       "Pessoa",
}


# LOGGING

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "detector.log")),
        logging.StreamHandler(),
    ]
)
log = logging.getLogger(__name__)

# CSV diário
csv_path = os.path.join(LOG_DIR, f"ocorrencias_{datetime.now():%Y%m%d}.csv")
csv_headers = ["timestamp", "camera", "pessoa_id", "infracoes", "imagem"]

if not os.path.exists(csv_path):
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=csv_headers).writeheader()



# ENVIO DE E-MAIL

ultimo_email_enviado: datetime | None = None

def montar_corpo_email(ocorrencias: list[dict]) -> str:
    linhas = [
        "<h2 style='color:#c0392b'>⚠️ Alerta de EPI — Sistema de Monitoramento</h2>",
        f"<p><b>Data/Hora:</b> {datetime.now():%d/%m/%Y %H:%M:%S}</p>",
        f"<p><b>Camera:</b> {VIDEO_SOURCE}</p>",
        "<hr>",
    ]
    for oc in ocorrencias:
        linhas.append(f"<h3>Pessoa {oc['pessoa_id']}</h3><ul>")
        for inf in oc["infracoes"]:
            linhas.append(f"<li>🔴 {LABEL_PT.get(inf, inf)}</li>")
        linhas.append("</ul>")
    linhas.append("<p style='color:gray;font-size:12px'>Mensagem automática — Sistema de Detecção de EPIs</p>")
    return "".join(linhas)


def enviar_email(ocorrencias: list[dict], imagem_path: str) -> None:
    global ultimo_email_enviado

    agora = datetime.now()
    if ultimo_email_enviado:
        delta = (agora - ultimo_email_enviado).total_seconds()
        if delta < EMAIL_COOLDOWN_SEG:
            log.info(f"E-mail em cooldown ({int(EMAIL_COOLDOWN_SEG - delta)}s restantes)")
            return

    try:
        msg = MIMEMultipart("related")
        msg["Subject"] = f"[ALERTA EPI] {agora:%d/%m/%Y %H:%M:%S} — Câmera {VIDEO_SOURCE}"
        msg["From"]    = EMAIL_REMETENTE
        msg["To"]      = EMAIL_DESTINATARIO

        msg.attach(MIMEText(montar_corpo_email(ocorrencias), "html"))

        with open(imagem_path, "rb") as img_file:
            img = MIMEImage(img_file.read())
            img.add_header("Content-Disposition", "attachment", filename=os.path.basename(imagem_path))
            msg.attach(img)

        with smtplib.SMTP(EMAIL_SMTP, EMAIL_PORTA) as smtp:
            smtp.ehlo()
            smtp.starttls()
            smtp.login(EMAIL_REMETENTE, EMAIL_SENHA)
            smtp.sendmail(EMAIL_REMETENTE, EMAIL_DESTINATARIO, msg.as_string())

        ultimo_email_enviado = agora
        log.info(f" E-mail enviado para {EMAIL_DESTINATARIO}")

    except Exception as e:
        log.error(f"Falha ao enviar e-mail: {e}")



# IoU — associação EPI ↔ pessoa

def iou(boxA: tuple, boxB: tuple) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    return inter / (areaA + areaB - inter + 1e-6)


#Frame
COR_OK       = (0, 200, 80)    # verde
COR_INFRAÇÃO = (0, 60, 220)    # vermelho (BGR)
COR_CELULAR  = (0, 165, 255)   # laranja
COR_TEXTO    = (255, 255, 255)

def desenhar_pessoa(frame, pessoa: dict, idx: int) -> None:
    x1, y1, x2, y2 = pessoa["bbox"]
    tem_infracao = bool(pessoa["epis_faltando"]) or pessoa["celular"]
    cor = COR_INFRAÇÃO if tem_infracao else COR_OK

    cv2.rectangle(frame, (x1, y1), (x2, y2), cor, 2)

    linhas = [f"Pessoa {idx}"]
    if pessoa["celular"]:
        linhas.append(" Celular!")
    for epi in pessoa["epis_faltando"]:
        linhas.append(f"✗ {LABEL_PT.get(epi, epi)}")
    if not tem_infracao:
        linhas.append("✓ EPI OK")

    for i, linha in enumerate(linhas):
        cy = y1 - 10 - (len(linhas) - 1 - i) * 18
        cv2.putText(frame, linha, (x1, max(cy, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, cor, 2)

# SALVAR IMAGEM + LOG CSV
def registrar_infracao(frame, ocorrencias: list[dict]) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    img_path = os.path.join(OUTPUT_DIR, f"infracao_{ts}.jpg")
    cv2.imwrite(img_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers)
        for oc in ocorrencias:
            writer.writerow({
                "timestamp": datetime.now().isoformat(),
                "camera":    VIDEO_SOURCE,
                "pessoa_id": oc["pessoa_id"],
                "infracoes": " | ".join(oc["infracoes"]),
                "imagem":    img_path,
            })

    log.info(f" Infração salva: {img_path}")
    return img_path

# INICIALIZAÇÃO
log.info("Carregando modelo YOLO...")
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    log.error(" Não foi possível abrir a câmera.")
    exit(1)

log.info("Sistema iniciado. Pressione ESC para sair.")
# LOOP PRINCIPAL
while True:
    ret, frame = cap.read()
    if not ret:
        log.warning("Falha ao ler frame — encerrando.")
        break

    # --- Inferência ---
    results = model(frame, conf=CONF_THRESHOLD, verbose=False)

    deteccoes: list[dict] = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf  = float(box.conf[0])
            label = model.names[int(box.cls[0])]
            deteccoes.append({"label": label, "conf": conf, "bbox": (x1, y1, x2, y2)})

            # Bounding box de cada detecção bruta (tom neutro)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 180, 180), 1)

    # --- Separar pessoas ---
    pessoas: list[dict] = [
        {"bbox": d["bbox"], "epis_ok": [], "epis_faltando": [], "celular": False}
        for d in deteccoes if d["label"] == "person"
    ]

    # --- Associar EPIs às pessoas via IoU ---
    for det in deteccoes:
        if det["label"] == "person":
            continue
        for pessoa in pessoas:
            if iou(pessoa["bbox"], det["bbox"]) > IOU_THRESHOLD:
                lbl = det["label"]
                if lbl in LABEL_CELULAR:
                    pessoa["celular"] = True
                elif lbl in EPI_FALTANDO:
                    pessoa["epis_faltando"].append(lbl)
                elif lbl in EPI_OK:
                    pessoa["epis_ok"].append(lbl)

    # --- Desenhar resultado por pessoa ---
    for i, pessoa in enumerate(pessoas):
        desenhar_pessoa(frame, pessoa, i)

    # --- Verificar infrações ---
    ocorrencias = []
    for i, pessoa in enumerate(pessoas):
        infracoes = list(pessoa["epis_faltando"])
        if pessoa["celular"]:
            infracoes.append("cellphone")
        if infracoes:
            ocorrencias.append({"pessoa_id": i, "infracoes": infracoes})

    # --- Registrar e alertar se houver infrações ---
    if ocorrencias:
        img_path = registrar_infracao(frame, ocorrencias)
        enviar_email(ocorrencias, img_path)

    # --- Preview ---
    if SHOW_PREVIEW:
        status = f"Pessoas: {len(pessoas)} | Infracoes: {len(ocorrencias)}"
        cv2.putText(frame, status, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.imshow("Sistema EPI", frame)
        if cv2.waitKey(1) == 27:
            log.info("Encerrado pelo usuário.")
            break

cap.release()
cv2.destroyAllWindows()
log.info("Sistema finalizado.")
