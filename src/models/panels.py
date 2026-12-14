"""Explicit acoustic model columns and units."""

CORE = {
    "f0_st_median": "semitones re 1 Hz", "f0_st_iqr": "semitones",
    "f0_st_slope": "semitones/s", "jitter_local": "ratio", "shimmer_local": "ratio",
    "hnr_db": "dB", "f1_median": "Hz", "f2_median": "Hz", "f3_median": "Hz",
    "alpha_ratio_db": "dB", "speech_ratio": "ratio", "pause_rate_hz": "Hz",
    "speaking_rate_proxy": "peaks/s",
}
MFCC = {f"mfcc_{i}_{stat}": "coefficient" for stat in ("mean", "std") for i in range(1, 14)}
BREATH = {"aperiodic_high_entropy_ratio": "ratio", "breath_to_voiced_gap_ms": "ms"}
CORE_12 = {col: unit for col, unit in CORE.items() if col != "alpha_ratio_db"}
PANELS = {
    "duration": {"duration_sec": "s"}, "core_12": CORE_12, "core_13": CORE,
    "mfcc_26": MFCC, "comb_38": CORE_12 | MFCC, "comb_39": CORE | MFCC,
}
