"""
Детектор кашля COVID-19 в реальном времени (микрофон ноутбука).
Дообучать ничего не надо: используются готовые веса из cough_model.pt.

Как запустить:
    pip install torch torchaudio sounddevice numpy
    python realtime_cough.py

Параметры командной строки:
    --list-devices        вывести доступные микрофоны
    --device N            номер микрофона
    --threshold 0.6       порог срабатывания (если не задан - берётся из модели)
    --gate 0.004          порог громкости (RMS), всё что тише - тишина; 0 отключает проверку
"""
import argparse
import sys
import threading
import time

import numpy as np
import sounddevice as sd
import torch
import torch.nn as nn
import torchaudio

SAMPLE_RATE = 16000


class CoughNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=512, win_length=400, hop_length=160,
            n_mels=64, f_min=50, f_max=7500)
        self.bn0 = nn.BatchNorm2d(1)

        def conv_block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                nn.MaxPool2d(2))

        self.features = nn.Sequential(
            conv_block(1, 16), conv_block(16, 32), conv_block(32, 64), conv_block(64, 128))
        self.drop = nn.Dropout(0.4)
        self.fc = nn.Linear(128, 1)

    def forward(self, wav):
        spec = self.mel(wav)
        spec = torch.log(spec + 1e-6).unsqueeze(1)
        spec = self.bn0(spec)
        spec = self.features(spec)
        spec = spec.mean(dim=(2, 3))
        return self.fc(self.drop(spec)).squeeze(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="cough_model.pt")
    parser.add_argument("--device", type=int, default=8)
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--gate", type=float, default=0.004)
    parser.add_argument("--hop", type=float, default=0.25, help="интервал между предсказаниями (сек)")
    parser.add_argument("--cooldown", type=float, default=1.0, help="минимальная пауза между двумя кашлями (сек)")
    opts = parser.parse_args()

    if opts.list_devices:
        print(sd.query_devices())
        return

    # загрузка модели
    checkpoint = torch.load(opts.model, map_location="cpu")
    config = checkpoint["config"]
    window_sec = config["win_sec"]
    threshold = opts.threshold if opts.threshold is not None else config["threshold"]
    net = CoughNet()
    net.load_state_dict(checkpoint["state_dict"])
    net.eval()
    torch.set_num_threads(2)
    print(f"Модель загружена (val AUC={config['val_auc']:.3f}), порог={threshold:.2f}")

    # настройка микрофона
    mic_info = sd.query_devices(opts.device, "input")
    mic_rate = SAMPLE_RATE
    try:
        sd.check_input_settings(device=opts.device, samplerate=SAMPLE_RATE, channels=1)
    except Exception:
        mic_rate = int(mic_info["default_samplerate"])
    print(f"Микрофон: {mic_info['name']} | частота {mic_rate} Гц")

    window_len = int(mic_rate * window_sec)
    audio_buf = np.zeros(window_len, dtype=np.float32)
    buf_lock = threading.Lock()

    def on_audio(indata, frames, time_info, status):
        nonlocal audio_buf
        chunk = indata[:, 0].astype(np.float32)
        with buf_lock:
            if len(chunk) < window_len:
                audio_buf = np.concatenate([audio_buf[len(chunk):], chunk])
            else:
                audio_buf = chunk[-window_len:]

    total = 0
    last_cough_time = 0.0
    print("\nСлушаю...  (Ctrl+C - выход)\n")
    try:
        with sd.InputStream(device=opts.device, channels=1, samplerate=mic_rate,
                            blocksize=int(mic_rate * 0.05), callback=on_audio):
            while True:
                time.sleep(opts.hop)
                with buf_lock:
                    window = audio_buf.copy()
                level = float(np.sqrt(np.mean(window ** 2)))

                if level < opts.gate:
                    score = 0.0
                else:
                    wav = torch.from_numpy(window).unsqueeze(0)
                    if mic_rate != SAMPLE_RATE:
                        wav = torchaudio.functional.resample(wav, mic_rate, SAMPLE_RATE)
                    wav = wav.clamp(-1, 1)
                    with torch.no_grad():
                        score = float(torch.sigmoid(net(wav))[0])

                now = time.time()
                if score >= threshold and now - last_cough_time > opts.cooldown:
                    last_cough_time = now
                    total += 1
                    print(f"\r{' ' * 70}\r>>> КАШЕЛЬ #{total}  [{time.strftime('%H:%M:%S')}]  "
                          f"уверенность {score:.0%}")

                bar = "#" * int(score * 20)
                sys.stdout.write(f"\r  вероятность кашля: [{bar:<20}] {score:4.0%} | громкость {level:.4f}   ")
                sys.stdout.flush()
    except KeyboardInterrupt:
        print(f"\n\nОстановлено. Всего кашлей: {total}")


if __name__ == "__main__":
    main()
