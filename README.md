# Vogel-Erkennung & Klassifikation (PC + optionaler Mikrokontroller)

Dieses Projekt erkennt Vögel über eine Webcam (mit YOLO), bestimmt die Vogelart (mit HuggingFace `chriamue/bird-species-classifier`) und sendet optional die Bildkoordinaten sowie einen Zielwinkel (`X,Y,ANGLE`) über die serielle Schnittstelle an einen Mikrokontroller.

## Voraussetzungen

- **Python 3.10 – 3.12**
- Eine angeschlossene **Webcam**
- **Internetverbindung beim ersten Start** (lädt automatisch die YOLO- und HuggingFace-Modellgewichte herunter)
- *Optional:* Mikrokontroller (z. B. ESP32 oder Arduino) über USB angeschlossen

---

## Installation

### 1. Repository klonen
```bash
git clone <DEINE-REPO-URL>
cd <DEIN-REPO-ORDNER>

2. Virtuelle Umgebung erstellen und aktivieren

Windows (PowerShell):

python -m venv .venv
.venv\Scripts\Activate.ps1

macOS / Linux:

python3 -m venv .venv
source .venv/bin/activate

3. Abhängigkeiten installieren

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

(Hinweis: Falls eine NVIDIA-GPU vorhanden ist und CUDA genutzt werden soll, torch ggf. nach der offiziellen PyTorch-Anleitung für die passende CUDA-Version installieren. Ohne GPU läuft das Programm automatisch auf der CPU.)

________________________________________________________

Programm starten
Reiner PC-Modus (ohne Mikrokontroller)

python KIRanger.py

Mit Mikrokontroller (serielle Ausgabe)
Windows (Beispiel COM3):

python KIRanger.py --port COM3 --baudrate 115200

macOS (Beispiel /dev/cu.usbserial-0001):

python KIRanger.py --port /dev/cu.usbserial-0001 --baudrate 115200

Linux (Beispiel /dev/ttyUSB0):

python KIRanger.py --port /dev/ttyUSB0 --baudrate 115200

Wichtige Optionen
Option                  Standard        Beschreibung
--camera <Index>        0               Kamera-Index wählen (falls mehrere 
                                        Kameras angeschlossen sind, z. B. 1)
--port <Port>           keiner          Serieller Port des Mikrokontrollers 
                                        (ohne Angabe läuft das Skript nur auf 
                                        dem PC)
--baudrate <Rate>       115200          Baudrate für die serielle Verbindung
--send-interval <Sek>   0.05            Mindestabstand zwischen zwei gesendeten 
                                        Nachrichten in Sekunden
--conf-threshold <Wert> 0.60            Mindest-Konfidenz (0.0 – 1.0) für die 
                                        Vogelart
--headless              aus             Startet ohne OpenCV-Vorschaufenster

Beenden des Programms im Vorschaufenster mit der Taste q.

Serielles Datenformat (PC -> Mikrokontroller)
Pro erkantem Ziel wird eine Zeile im ASCII-Format gesendet:
X,Y,ANGLE\n

*   X, Y: Mittelpunkt der Bounding-Box im Kamerabild (in Pixeln)

*   ANGLE: Auf 0 bis 180 Grad umgerechnete X-Position (z. B. für einen Servo)
