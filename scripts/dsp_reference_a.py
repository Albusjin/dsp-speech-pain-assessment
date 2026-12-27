"""A 端复核用的独立参考实现。仅需 NumPy、SciPy。输入为单句 16 kHz 单声道浮点波形。"""
import numpy as np
from scipy.fft import rfft
from scipy.signal import butter, sosfiltfilt


def extract(wave, sr=16000):
    """返回六个备选面板。每次只用其中一组追加到原 DSP37，避免重复列。"""
    x = np.asarray(wave)
    if sr != 16000 or x.ndim != 1 or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("请先转为 16 kHz 单声道浮点波形。16 位 PCM 除以 32768。")
    if x.size <= 640+8*160 or np.ptp(x) == 0:
        raise ValueError("常量信号或有效帧数不足 10，请保留失败标记。")
    sos = butter(6, 150, "high", fs=sr, output="sos")
    x = sosfiltfilt(sos, x.astype("f4")).astype("f4").astype(float)
    x -= x.mean()
    rms = np.sqrt(np.mean(x*x))
    if not np.isfinite(rms) or rms == 0:
        raise ValueError("高通后波形无效。")
    x /= rms
    # 与项目 frame_signal 一致，仅将最后不足一帧的尾部补零。
    x = np.pad(x, (0, (640-len(x)) % 160))
    frames = np.lib.stride_tricks.sliding_window_view(x, 640)[::160]
    order = np.argsort(np.mean(frames**2, axis=1), kind="stable")
    n = len(frames)//4
    power = abs(rfft(frames*np.hamming(640), n=1024, axis=1)[:, :512])**2
    merged = power.reshape(len(frames), 256, 2).mean(axis=2)
    db = 10*np.log10(np.maximum(merged, 1e-9))
    q, a = db[order[:n]].mean(0), db[order[-n:]].mean(0)
    # 模拟旧缓存先以 float32 存储各分支再以 float64 建模的顺序。
    q, a, diff = [v.astype("f4").astype(float) for v in (q, a, a-q)]
    return dict(quiet_all=q, quiet_low=q[:16], quiet_mid=q[48:112],
                quiet_pool=q[:16].reshape(4, 4).mean(1),
                active_low=a[:16], contrast_low=diff[:16])


if __name__ == "__main__":
    t = np.arange(16017)/16000
    wave = (.25+.2*np.sin(2*np.pi*3*t))*np.sin(2*np.pi*300*t)
    z = extract(wave)
    assert np.argmax(z["active_low"]) == 9
    assert all(np.isfinite(a).all() for a in z.values())
    np.testing.assert_allclose(z["active_low"]-z["quiet_low"], z["contrast_low"], atol=2e-5)
    print("OK", {k: len(v) for k, v in z.items()})
