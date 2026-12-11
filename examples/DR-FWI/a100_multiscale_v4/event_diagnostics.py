"""沿用 V3 多事件窗与匹配算法，用固定的 V4 宽频留出观测做时移诊断。"""
import numpy as np
from scipy.signal import correlate, find_peaks, hilbert

import common as c

SETTINGS = dict(event_max_search_lag_s=0.5, event_min_correlation=0.8, event_min_peak_gap=0.05)
EVENT_CODES = {"reliable": 0, "record_boundary": 1, "no_variance": 2, "search_boundary": 3,
               "low_correlation": 4, "ambiguous": 5, "no_band_energy": 6}


# 以下三个函数来自 V3 diagnose_v3.py 的固定事件窗、单窗匹配和风险汇总。
def observed_windows(reference, envelope, dt, f_peak, band_hz):
    """从观测 [炮,时间,道] 固定事件窗，中心/边界为样点，有效频率为 Hz。"""
    half = round(1 / (dt * f_peak))
    min_gap = round(2 / (dt * f_peak))
    length = 2 * half + 1
    nfft = 8 * length
    freq = np.fft.rfftfreq(nfft, dt)
    band = (freq >= band_hz[0]) & (freq <= band_hz[1])
    taper = np.hanning(length)
    catalog = []
    for shot, receiver in np.ndindex(reference.shape[0], reference.shape[2]):
        trace = envelope[shot, :, receiver]
        peak = float(trace.max())
        if peak < 1e-12:
            continue
        events, _ = find_peaks(trace, height=0.1 * peak, distance=min_gap)
        for center in events:
            left, right = int(center - half), int(center + half + 1)
            effective_frequency = 0.0
            if left >= 0 and right <= len(trace):
                # 用加窗观测波形的频带内功率谱质心定义局部有效频率。
                window = reference[shot, left:right, receiver].astype(np.float64)
                power = np.abs(np.fft.rfft((window - window.mean()) * taper, nfft)[band]) ** 2
                if power.sum() > 0:
                    effective_frequency = float(np.dot(freq[band], power) / power.sum())
            catalog.append((shot, receiver, int(center), left, right, effective_frequency))
    dtype = [(name, np.int32) for name in ("shot", "receiver", "center", "left", "right")]
    return np.array(catalog, dtype=dtype + [("f_eff_hz", np.float64)])


def match_event(observed, predicted, left, right, dt, f_peak, f_eff, settings=SETTINGS):
    """用包络 Pearson 相关匹配单窗。正时移（秒）表示合成较晚。"""
    def result(reason, lag=None, peak=None, second=None):
        return dict(reason=reason, lag_s=lag, correlation=peak, second_peak=second,
                    chi=2 * f_eff * abs(lag) if reason == "reliable" else None)

    if left < 0 or right > len(observed):
        return result("record_boundary")
    event = observed[left:right].astype(np.float64)
    event -= event.mean()
    if event.std() < 1e-12:
        return result("no_variance")
    if f_eff <= 0:
        return result("no_band_energy")
    max_lag = round(settings["event_max_search_lag_s"] / dt)
    lo, hi = max(0, left - max_lag), min(len(predicted), right + max_lag)
    search = predicted[lo:hi].astype(np.float64)
    length = len(event)
    if len(search) < length:
        return result("record_boundary")
    search -= search.mean()
    sums = np.r_[0.0, np.cumsum(search)]
    squares = np.r_[0.0, np.cumsum(search ** 2)]
    window_sums = sums[length:] - sums[:-length]
    energy = np.maximum(0.0, squares[length:] - squares[:-length] - window_sums ** 2 / length)
    valid = energy >= length * 1e-24
    if not valid.any():
        return result("no_variance")
    numerator = correlate(search, event, mode="valid", method="auto")
    scores = np.divide(numerator, np.sqrt(energy) * np.linalg.norm(event),
                       out=np.full_like(numerator, -np.inf), where=valid)
    index = int(scores.argmax())
    lag = (lo + index - left) * dt
    peak = float(np.clip(scores[index], -1.0, 1.0))
    if index in (0, len(scores) - 1):
        return result("search_boundary" if abs(round(lag / dt)) == max_lag else "record_boundary", lag, peak)
    if peak < settings["event_min_correlation"]:
        return result("low_correlation", lag, peak)
    # 次峰取独立局部极大值（含搜索端点），避免把同一相关峰的肩部算作歧义。
    local_peaks, _ = find_peaks(np.r_[-np.inf, scores, -np.inf])
    local_peaks -= 1
    alternative = local_peaks[(np.abs(local_peaks - index) * dt >= 0.5 / f_peak) & valid[local_peaks]]
    second = float(np.clip(scores[alternative].max(), -1, 1)) if alternative.size else None
    reason = "ambiguous" if second is not None and peak - second < settings["event_min_peak_gap"] else "reliable"
    return result(reason, lag, peak, second)
def event_summary(codes, chi):
    total = len(codes)
    reliable = codes == EVENT_CODES["reliable"]
    high = int(np.count_nonzero(reliable & (chi > 1)))
    unreliable = int(np.count_nonzero(~reliable))
    return dict(total=total, high=high, unreliable=unreliable,
                R_low=high / total if total else None, R_upper=(high + unreliable) / total if total else None,
                status_counts={name: int(np.count_nonzero(codes == code)) for name, code in EVENT_CODES.items()})


def catalog_for_holdout(obs, manifest):
    """从统一 15 Hz 频带的留出观测生成可重复使用的事件窗。"""
    stage = c.STAGES[-1]
    peak_hz = manifest["wavelets"][stage["file"]]["f_peak_hz"]
    envelope = np.abs(hilbert(obs, axis=1))
    return observed_windows(obs, envelope, c.DT, peak_hz, stage["band_hz"]), envelope, peak_hz


def matched_holdout(catalog, envelope, predicted, peak_hz):
    """按冻结窗返回所有匹配数组及风险区间，时移单位为秒。"""
    predicted_envelope = np.abs(hilbert(predicted, axis=1))
    status = np.empty(len(catalog), dtype=np.uint8)
    lag, chi, correlation, second = (np.full(len(catalog), np.nan) for _ in range(4))
    for index, (shot, rec, _, left, right, frequency) in enumerate(catalog):
        row = match_event(envelope[shot, :, rec], predicted_envelope[shot, :, rec],
                          left, right, c.DT, peak_hz, frequency)
        status[index] = EVENT_CODES[row["reason"]]
        for dest, key in ((lag, "lag_s"), (chi, "chi"), (correlation, "correlation"), (second, "second_peak")):
            if row[key] is not None:
                dest[index] = row[key]
    reliable = status == EVENT_CODES["reliable"]
    quantiles = np.quantile(np.abs(lag[reliable]), [.5, .9]).tolist() if reliable.any() else [None, None]
    by_shot = {str(int(shot)): event_summary(status[catalog["shot"] == shot], chi[catalog["shot"] == shot])
               for shot in np.unique(catalog["shot"])}
    report = event_summary(status, chi)
    report.update(reliable=int(reliable.sum()), p50_abs_lag_s=quantiles[0], p90_abs_lag_s=quantiles[1], by_shot=by_shot)
    return report, dict(status=status, lag_s=lag, chi=chi, correlation=correlation, second_peak=second)
