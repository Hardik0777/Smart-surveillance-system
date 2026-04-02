\# Smart Surveillance System



An AI-powered real-time surveillance system with 18 intelligent monitoring features including person detection, mask classification, restricted zone monitoring, tracking, heatmaps, alerts, and analytics reporting.



Built using YOLOv5, MobileNetV2, OpenCV, ONNX, TensorRT, Telegram Bot API, and SQLite.  

Designed for both PC deployment and NVIDIA Jetson Nano edge deployment.



!\[Surveillance Report](reports/surveillance\_report.png)



\---



\## Features



1\. Person Detection (YOLOv5)

2\. Mask Classification (MobileNetV2)

3\. Multiple Restricted Zones

4\. Social Distance Detection

5\. Heatmap Visualization

6\. Person Tracking with Trails

7\. Dwell Time Detection

8\. Auto Video Recording

9\. Privacy Mode (Face Blur)

10\. CSV Logging

11\. Auto Screenshots

12\. Sound Alarm

13\. Live Graphs

14\. Telegram Alerts with Photos

15\. Entry/Exit Counter

16\. Crowd Density Level

17\. Loitering Detection

18\. Database Storage



\---



\## Project Structure



```text

Smart-surveillance-system/

├── README.md

├── requirements.txt

├── .gitignore

├── src/

│   ├── pc\_version.py

│   ├── jetson\_version.py

│   └── train\_mask\_classifier.py

├── models/

│   ├── mask\_classifier.onnx

│   └── mask\_classifier.pth

├── reports/

│   ├── generate\_report.py

│   ├── surveillance\_report.png

│   └── final\_analytics\_report.png

└── screenshots1/

```



\---



\## Tech Stack



\- Python

\- PyTorch

\- YOLOv5

\- MobileNetV2

\- OpenCV

\- ONNX

\- TensorRT FP16

\- SQLite

\- Telegram Bot API

\- NVIDIA Jetson Nano



\---



\## Models Used



\### 1. YOLOv5

Used for real-time person detection in surveillance footage.



\### 2. MobileNetV2

Used for face mask classification with transfer learning.



\- Classification: Mask / No Mask

\- Reported Accuracy: 100 percent



\---



\## Supported Platforms



\### PC Version

\- Python 3.10

\- GPU recommended

\- Full 18-feature system



Run:

```bash

python src/pc\_version.py

```



\### Jetson Nano Version

\- Python 3.6

\- TensorRT FP16 optimized

\- Reduced resolution and memory optimizations for edge inference



Run:

```bash

python src/jetson\_version.py

```



\---



\## Installation



\### 1. Clone the repository

```bash

git clone https://github.com/Hardik0777/Smart-surveillance-system.git

cd Smart-surveillance-system

```



\### 2. Create virtual environment

```bash

python -m venv venv

venv\\Scripts\\activate

```



\### 3. Install dependencies

```bash

pip install -r requirements.txt

```



\### 4. Clone YOLOv5

```bash

git clone https://github.com/ultralytics/yolov5.git

cd yolov5

pip install -r requirements.txt

cd ..

```



\### 5. Add YOLOv5 ONNX model

Place `yolov5s.onnx` in the project root directory before running the system.



\---



\## Training



To train the mask classifier:



```bash

python src/train\_mask\_classifier.py

```



\---



\## Report Generation



To generate final analytics report:



```bash

python reports/generate\_report.py

```



\---



\## Output Features



The system can generate:



\- Real-time surveillance overlays

\- Restricted zone breach alerts

\- Telegram alerts with photos

\- CSV log files

\- SQLite event storage

\- Automatic screenshots

\- Auto-recorded video clips

\- Heatmaps

\- Analytics reports



\---



\## Screenshots and Reports



\### Reports

\- `reports/surveillance\_report.png`

\- `reports/final\_analytics\_report.png`



\### Captured Screenshots

Saved in:

\- `screenshots1/`



\---



\## Notes



\- `yolov5s.onnx` is not included in the repository due to size.

\- Dataset and training folders are not uploaded.

\- Telegram bot token should be replaced with placeholder values before public upload.

\- Auto-generated logs, recordings, and database files are excluded from GitHub.



\---



\## Author



Hardik Aggarwal



GitHub: \[Hardik0777](https://github.com/Hardik0777)



\---



\## License



This project is for educational and research purposes.

