import argparse
import time
import cv2
import serial
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification
from ultralytics import YOLO

MODEL_ID = "chriamue/bird-species-classifier"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vogel erkennen, klassifizieren und optional Koordinaten an einen Mikrokontroller senden."
    )
    parser.add_argument("--camera", type=int, default=0, help="Kamera-Index (Standard: 0)")
    parser.add_argument(
        "--port",
        type=str,
        default=None,
        help="Serieller Port (z. B. COM3 unter Windows, /dev/ttyUSB0 unter Linux). Leer lassen für Betrieb ohne MCU.",
    )
    parser.add_argument("--baudrate", type=int, default=115200, help="Baudrate (Standard: 115200)")
    parser.add_argument(
        "--send-interval",
        type=float,
        default=0.05,
        help="Mindestabstand zwischen zwei Nachrichten in Sekunden (Standard: 0.05s = 20 Hz)",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.60,
        help="Mindest-Konfidenz der Vogelart für Zielauswahl und Versand (Standard: 0.60)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Kein OpenCV-Fenster öffnen (nützlich auf Servern oder Systemen ohne GUI)",
    )
    return parser.parse_args()


def open_serial_optional(port: str | None, baudrate: int) -> serial.Serial | None:
    if not port:
        print("Hinweis: Kein --port angegeben. Läuft im reinen PC-Modus ohne Mikrokontroller.")
        return None
    try:
        ser = serial.Serial(port, baudrate, timeout=0.1)
        time.sleep(2.0)  # Viele Boards (z. B. Arduino) starten beim Öffnen der Serial-Verbindung neu
        print(f"Verbunden mit {port} @ {baudrate} Baud")
        return ser
    except serial.SerialException as exc:
        print(f"Warnung: Konnte Port {port} nicht öffnen ({exc}). Fahre ohne serielle Ausgabe fort.")
        return None


def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Verwende Gerät: {device}")

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    classifier = AutoModelForImageClassification.from_pretrained(MODEL_ID).to(device)
    classifier.eval()

    detector = YOLO("yolo26n.pt")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(
            f"Kamera {args.camera} kann nicht geöffnet werden. Bitte mit --camera <Index> testen."
        )

    ser = open_serial_optional(args.port, args.baudrate)
    last_send_time = 0.0
    show_ui = not args.headless

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Warnung: Kein Kamerabild empfangen, breche Schleife ab.")
                break

            display = frame.copy() if show_ui else None
            h, w = frame.shape[:2]

            # COCO-Klasse 14 = bird
            result = detector.predict(frame, classes=[14], conf=0.30, verbose=False)[0]
            best_target = None  # (area, center_x, center_y, name, class_conf)

            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    x1, x2 = max(0, x1), min(w, x2)
                    y1, y2 = max(0, y1), min(h, y2)

                    if x2 <= x1 or y2 <= y1:
                        continue

                    bird_crop = frame[y1:y2, x1:x2]
                    if bird_crop.size == 0:
                        continue

                    rgb_crop = cv2.cvtColor(bird_crop, cv2.COLOR_BGR2RGB)
                    image = Image.fromarray(rgb_crop)

                    inputs = processor(images=image, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items()}

                    with torch.inference_mode():
                        logits = classifier(**inputs).logits
                        probabilities = torch.softmax(logits, dim=-1)[0]

                    class_id = int(probabilities.argmax().item())
                    class_conf = float(probabilities[class_id].item())

                    labels = classifier.config.id2label
                    name = labels.get(class_id, labels.get(str(class_id), str(class_id)))

                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    area = (x2 - x1) * (y2 - y1)

                    if display is not None:
                        label = f"{name} {class_conf:.2f}" if class_conf > args.conf_threshold else "Bird"
                        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(
                            display,
                            label,
                            (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2,
                        )

                    if class_conf > args.conf_threshold:
                        if best_target is None or area > best_target[0]:
                            best_target = (area, center_x, center_y, name, class_conf)

            now = time.monotonic()
            if best_target is not None and (now - last_send_time) >= args.send_interval:
                _, cx, cy, name, conf = best_target
                angle_x = int(max(0, min(180, (cx / max(1, w)) * 180)))
                line = f"{cx},{cy},{angle_x}\n"

                if ser is not None and ser.is_open:
                    ser.write(line.encode("utf-8"))

                last_send_time = now
                print(f"Ziel: {line.strip()} ({name}, {conf:.2f})")

            if show_ui and display is not None:
                try:
                    cv2.imshow("Voegelerkennung", display)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error:
                    print("Hinweis: GUI nicht verfügbar, wechsle in Headless-Modus.")
                    show_ui = False
    finally:
        cap.release()
        if show_ui:
            cv2.destroyAllWindows()
        if ser is not None and ser.is_open:
            ser.close()


if __name__ == "__main__":
    main()
