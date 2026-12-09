"""
Обучение детектора кашля COVID-19 на датасете
andrewmvd/covid19-cough-audio-classification (COUGHVID).
"""
import argparse
import glob
import os
import random
import shutil
import subprocess
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

SAMPLE_RATE = 16000          # частота дискретизации
WIN_SEC = 1.5                # длина окна для сети (сек)
WIN = int(SAMPLE_RATE * WIN_SEC)
CACHE_SEC = 2.0              # в кэше лежит 2 сек, на обучении вырезаем случайные 1.5 сек
CACHE_LEN = int(SAMPLE_RATE * CACHE_SEC)
AUDIO_EXT = (".webm", ".ogg", ".wav", ".mp3", ".flac", ".m4a")


# ----------------------------------------------------------------------------
# Модель
# ----------------------------------------------------------------------------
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

    def forward(self, wav):                       # wav: (B, WIN), float32 в диапазоне [-1, 1]
        spec = self.mel(wav)
        spec = torch.log(spec + 1e-6).unsqueeze(1)
        spec = self.bn0(spec)
        spec = self.features(spec)
        spec = spec.mean(dim=(2, 3))
        return self.fc(self.drop(spec)).squeeze(1)  # логит


# ----------------------------------------------------------------------------
# Аудио
# ----------------------------------------------------------------------------
def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise SystemExit("ffmpeg не найден. Установите: pip install imageio-ffmpeg")


FFMPEG = find_ffmpeg()


def read_audio(path):
    """Читает файл любого формата (webm/ogg/wav) как mono float32 на 16 кГц через ffmpeg."""
    cmd = [FFMPEG, "-v", "quiet", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def cut_segment(audio, take_loudest):
    """Берёт CACHE_LEN отсчётов: либо самый громкий участок (обычно там кашель), либо случайный."""
    if len(audio) < CACHE_LEN:
        audio = np.pad(audio, (0, CACHE_LEN - len(audio)))
    if len(audio) == CACHE_LEN:
        return audio
    if take_loudest:
        step = 1600
        starts = np.arange(0, len(audio) - CACHE_LEN + 1, step)
        csum = np.concatenate([[0.0], np.cumsum(audio.astype(np.float64) ** 2)])
        energy = csum[starts + CACHE_LEN] - csum[starts]
        start = int(starts[np.argmax(energy)])
    else:
        start = random.randint(0, len(audio) - CACHE_LEN)
    return audio[start:start + CACHE_LEN]


def prepare_file(job):
    path, label = job
    try:
        audio = read_audio(path)
        if len(audio) < SAMPLE_RATE // 4:         # файл слишком короткий или битый
            return None
        # кашель: самый громкий участок; не кашель: в половине случаев громкий, в половине случайный
        take_loudest = True if label == 1 else (random.random() < 0.5)
        seg = cut_segment(audio, take_loudest)
        seg = np.clip(seg, -1, 1)
        return (seg * 32767).astype(np.int16), label
    except Exception:
        return None


# ----------------------------------------------------------------------------
# Подготовка данных
# ----------------------------------------------------------------------------
def get_dataset_dir(data_dir):
    if data_dir:
        return data_dir
    import kagglehub
    path = kagglehub.dataset_download("andrewmvd/covid19-cough-audio-classification")
    print("Датасет скачан в:", path)
    return path


def build_cache(opts):
    root = get_dataset_dir(opts.data_dir)

    meta = None
    for csv_path in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        try:
            table = pd.read_csv(csv_path)
        except Exception:
            continue
        if "cough_detected" in table.columns and "uuid" in table.columns:
            meta = table
            print("Метаданные:", csv_path, "| строк:", len(table))
            break
    if meta is None:
        raise SystemExit("Не удалось найти csv с колонками uuid и cough_detected")

    # словарь: имя файла без расширения -> путь к файлу
    audio_files = {}
    for p in glob.glob(os.path.join(root, "**", "*"), recursive=True):
        if p.lower().endswith(AUDIO_EXT):
            audio_files[os.path.splitext(os.path.basename(p))[0]] = p
    print("Найдено аудиофайлов:", len(audio_files))

    meta = meta[meta["uuid"].isin(audio_files.keys())].copy()
    meta["cough_detected"] = pd.to_numeric(meta["cough_detected"], errors="coerce")
    meta = meta.dropna(subset=["cough_detected"])

    pos = meta[meta["cough_detected"] >= opts.pos_thr]
    neg = meta[meta["cough_detected"] < opts.neg_thr]
    print(f"Кашель: {len(pos)} | Не кашель: {len(neg)} (до балансировки)")

    per_class = min(opts.max_per_class, len(pos), len(neg))
    pos = pos.sample(per_class, random_state=0)
    neg = neg.sample(per_class, random_state=0)
    print(f"Используем по {per_class} файлов на каждый класс")

    jobs = [(audio_files[u], 1) for u in pos["uuid"]] + [(audio_files[u], 0) for u in neg["uuid"]]
    random.shuffle(jobs)

    print("Декодирую аудио (самый долгий шаг, выполняется один раз)...")
    X, y = [], []
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for i, res in enumerate(pool.imap_unordered(prepare_file, jobs, chunksize=16), 1):
            if res is not None:
                X.append(res[0])
                y.append(res[1])
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)}")
    X = np.stack(X)
    y = np.array(y, dtype=np.int64)
    os.makedirs(opts.cache_dir, exist_ok=True)
    np.save(os.path.join(opts.cache_dir, "X.npy"), X)
    np.save(os.path.join(opts.cache_dir, "y.npy"), y)
    print("Кэш записан:", X.shape)
    return X, y


def load_or_build(opts):
    x_path = os.path.join(opts.cache_dir, "X.npy")
    y_path = os.path.join(opts.cache_dir, "y.npy")
    if os.path.exists(x_path) and os.path.exists(y_path) and not opts.rebuild:
        print("Читаю кэш из", opts.cache_dir)
        return np.load(x_path), np.load(y_path)
    return build_cache(opts)


# ----------------------------------------------------------------------------
# Датасет и аугментации
# ----------------------------------------------------------------------------
class CoughDS(torch.utils.data.Dataset):
    def __init__(self, X, y, train):
        self.X, self.y, self.train = X, y, train

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        wav = self.X[idx].astype(np.float32) / 32768.0
        label = int(self.y[idx])
        if self.train:
            start = random.randint(0, len(wav) - WIN)
        else:
            start = (len(wav) - WIN) // 2
        wav = wav[start:start + WIN].copy()

        if self.train:
            wav *= 10 ** (random.uniform(-12, 12) / 20)            # случайное изменение громкости
            if random.random() < 0.5:                               # добавляем шум микрофона
                wav += np.random.randn(WIN).astype(np.float32) * random.uniform(0.0005, 0.02)
            if label == 0 and random.random() < 0.15:               # искусственная тишина / фон
                amp = 10 ** random.uniform(-4, -1.8)
                noise = np.random.randn(WIN).astype(np.float32)
                if random.random() < 0.5:                           # "коричневый" шум (низкий гул)
                    noise = np.cumsum(noise)
                    noise = noise / (np.abs(noise).max() + 1e-6) * 3
                wav = noise * amp
        wav = np.clip(wav, -1.0, 1.0)
        return torch.from_numpy(wav), torch.tensor(float(label))


def evaluate(net, loader, device):
    net.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            p = torch.sigmoid(net(xb.to(device))).cpu().numpy()
            all_probs.append(p)
            all_labels.append(yb.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


def best_threshold(probs, labels):
    best_t, best_f1 = 0.5, -1
    for t in np.arange(0.05, 0.96, 0.01):
        pred = probs >= t
        tp = np.sum(pred & (labels == 1))
        fp = np.sum(pred & (labels == 0))
        fn = np.sum(~pred & (labels == 1))
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-9)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, best_f1


# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=None, help="папка со скачанным датасетом (иначе скачается через kagglehub)")
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--rebuild", action="store_true", help="заново собрать кэш")
    parser.add_argument("--max-per-class", type=int, default=4000)
    parser.add_argument("--pos-thr", type=float, default=0.8, help="cough_detected >= значения - кашель")
    parser.add_argument("--neg-thr", type=float, default=0.2, help="cough_detected < значения - не кашель")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default="cough_model.pt")
    opts = parser.parse_args()

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    X, y = load_or_build(opts)
    print("Всего примеров:", len(y), "| кашель:", int(y.sum()), "| не кашель:", int((y == 0).sum()))

    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    train_loader = torch.utils.data.DataLoader(
        CoughDS(X_tr, y_tr, True), batch_size=opts.batch, shuffle=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(CoughDS(X_val, y_val, False), batch_size=opts.batch)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Устройство:", device)
    net = CoughNet().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=opts.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=opts.lr, epochs=opts.epochs, steps_per_epoch=len(train_loader))
    criterion = nn.BCEWithLogitsLoss()

    best_auc = -1
    for epoch in range(1, opts.epochs + 1):
        net.train()
        loss_sum, seen = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(net(xb), yb)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(xb)
            seen += len(xb)

        probs, labels = evaluate(net, val_loader, device)
        auc = roc_auc_score(labels, probs)
        thr, f1 = best_threshold(probs, labels)
        acc = float(np.mean((probs >= thr) == (labels == 1)))
        print(f"Эпоха {epoch:2d}/{opts.epochs} | loss {loss_sum / seen:.4f} | val AUC {auc:.4f} | "
              f"acc {acc:.4f} | F1 {f1:.4f} | порог {thr:.2f}")

        if auc > best_auc:
            best_auc = auc
            torch.save({
                "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                "config": {"sr": SAMPLE_RATE, "win_sec": WIN_SEC, "threshold": thr, "val_auc": float(auc)},
            }, opts.out)
            print(f"   -> новая лучшая модель сохранена: {opts.out}")

    # итоговый отчёт по лучшей модели
    checkpoint = torch.load(opts.out, map_location=device)
    net.load_state_dict(checkpoint["state_dict"])
    probs, labels = evaluate(net, val_loader, device)
    thr = checkpoint["config"]["threshold"]
    print("\nОтчёт на валидации (порог %.2f):" % thr)
    print(classification_report(labels, probs >= thr, target_names=["не кашель", "кашель"], digits=3))
    print("Готово. Скопируйте на ноутбук:", opts.out, "и realtime_cough.py")


if __name__ == "__main__":
    main()
