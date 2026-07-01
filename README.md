# Finger Peace Blur Detector

Project computer vision menggunakan Python untuk mendeteksi gesture tangan melalui kamera.
Ketika user menunjukkan gesture **peace / V sign**, tampilan kamera akan otomatis menjadi blur.

Project ini menggunakan:

- Python
- OpenCV
- MediaPipe Tasks API
- NumPy

## Fitur

- Deteksi tangan secara realtime dari webcam
- Deteksi gesture **peace / V sign**
- Efek blur otomatis ketika gesture peace terdeteksi
- Menggunakan MediaPipe Hand Landmarker
- Mendukung resolusi kamera HD
- Bisa menggunakan kamera bawaan laptop atau webcam external
- Bisa menampilkan titik landmark tangan

## Cara Kerja

Ketika program dijalankan:

1. Window kamera akan terbuka.
2. Arahkan tangan ke kamera.
3. Bentuk gesture peace / V sign.
4. Tampilan kamera akan otomatis menjadi blur.
5. Turunkan atau ubah gesture tangan, tampilan akan kembali normal.
6. Tekan tombol `Q` untuk keluar dari aplikasi.

## Struktur Project

```bash
finger_peace_blur_project/
├── main.py
├── requirements.txt
├── hand_landmarker.task
└── README.md
```

> Catatan: file `hand_landmarker.task` akan otomatis di-download jika belum tersedia.

## Requirement

Versi Python yang direkomendasikan:

```bash
Python 3.9 - 3.12
```

MediaPipe bisa bermasalah di beberapa versi Python tertentu.
Jika muncul error saat install atau import, gunakan **Python 3.12**.

## Instalasi

Clone repository:

```bash
git clone https://github.com/vikyfand30/foto-kita-blur-python.git
cd finger-peace-blur-project
```

Buat virtual environment:

```bash
python3 -m venv .venv
```

Aktifkan virtual environment.

Untuk macOS / Linux:

```bash
source .venv/bin/activate
```

Untuk Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

## Menjalankan Project

Jalankan aplikasi:

```bash
python3 main.py
```

Menjalankan dengan tampilan landmark tangan:

```bash
python3 main.py --show-landmarks
```

Menggunakan kamera lain:

```bash
python3 main.py --camera 1
```

Memaksa resolusi kamera HD:

```bash
python3 main.py --width 1920 --height 1080 --fps 30
```

Membuat tampilan window lebih lebar:

```bash
python3 main.py --window-width 1700 --window-height 900
```

Untuk webcam external, bisa coba codec MJPG:

```bash
python3 main.py --width 1920 --height 1080 --fps 30 --codec mjpg
```

## Download Model Manual

Jika model gagal di-download otomatis, download manual dengan command berikut:

```bash
curl -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

Lalu jalankan ulang:

```bash
python3 main.py
```

## Aturan Deteksi Gesture

Gesture peace akan terdeteksi ketika:

- Jari telunjuk terbuka
- Jari tengah terbuka
- Jari manis tertutup
- Jari kelingking tertutup
- Jari telunjuk dan jari tengah membentuk huruf V

## Masalah yang Sering Muncul

### 1. Kamera tidak terbuka

Coba gunakan index kamera lain:

```bash
python3 main.py --camera 1
```

atau:

```bash
python3 main.py --camera 2
```

Pastikan terminal atau code editor kamu memiliki izin akses kamera.

Untuk macOS:

```text
System Settings > Privacy & Security > Camera
```

Aktifkan permission untuk Terminal, iTerm, VS Code, atau aplikasi Python yang digunakan.

### 2. Kamera tidak Full HD

Program secara default meminta resolusi Full HD:

```bash
1920x1080
```

Namun beberapa kamera bawaan laptop hanya mendukung `1280x720` melalui OpenCV.
Program akan menampilkan resolusi kamera sebenarnya di terminal:

```bash
Actual camera resolution: 1280x720
Actual camera FPS       : 30.0
```

Jika hasilnya `1280x720`, berarti kamera atau driver membatasi resolusi yang tersedia.

### 3. Error MediaPipe

Jika muncul error seperti:

```bash
AttributeError: module 'mediapipe' has no attribute 'tasks'
```

atau:

```bash
ModuleNotFoundError: No module named 'mediapipe'
```

Install ulang dependencies:

```bash
python3 -m pip uninstall -y mediapipe
python3 -m pip install mediapipe opencv-python numpy
```

Jika error masih muncul, gunakan Python 3.12:

```bash
brew install python@3.12
rm -rf .venv
python3.12 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
python3 main.py
```

### 4. Permission kamera di macOS ditolak

Pastikan terminal memiliki izin akses kamera.

Buka:

```text
System Settings > Privacy & Security > Camera
```

Lalu aktifkan akses kamera untuk terminal atau code editor yang kamu gunakan.

## Contoh Command

Jalankan normal:

```bash
python3 main.py
```

Jalankan dengan landmark tangan:

```bash
python3 main.py --show-landmarks
```

Jalankan dengan window lebih lebar:

```bash
python3 main.py --window-width 1700 --window-height 900
```

Jalankan dengan webcam external:

```bash
python3 main.py --camera 1 --codec mjpg
```

## Dependencies

Contoh isi `requirements.txt`:

```txt
opencv-python>=4.10.0
mediapipe>=0.10.30
numpy>=1.26.0
```

## Teknologi yang Digunakan

- **OpenCV** untuk akses kamera dan image processing
- **MediaPipe** untuk deteksi landmark tangan
- **NumPy** untuk kalkulasi jarak antar landmark
- **Python** sebagai bahasa utama

## Kontrol Keyboard

| Tombol | Aksi                 |
| ------ | -------------------- |
| `Q`    | Keluar dari aplikasi |

## Lisensi

Project ini bersifat open source dan dapat digunakan dengan lisensi MIT.

## Author

Dibuat oleh **Viky Fand**.
