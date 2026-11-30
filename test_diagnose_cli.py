import numpy as np
import pandas as pd
import pytest
from diagnose_cli import analyze_csv


def test_clean_sine_rms_preserved(tmp_path):
    fs = 2000.0
    t = np.linspace(0, 0.5, int(fs * 0.5), endpoint=False)
    v = 5.0 * np.sin(2 * np.pi * 50 * t)

    csv_file = tmp_path / "clean.csv"
    out_png = tmp_path / "clean.png"
    pd.DataFrame({"time_s": t, "voltage_V": v}).to_csv(csv_file, index=False)

    metrics = analyze_csv(str(csv_file), fs=fs, cutoff_hz=80.0, output_png=str(out_png))
    expected_rms = 5.0 / np.sqrt(2)

    assert np.isclose(metrics["rms_v"], expected_rms, rtol=0.03)
    assert out_png.exists()


def test_high_frequency_noise_attenuated(tmp_path):
    fs = 2000.0
    t = np.linspace(0, 0.5, int(fs * 0.5), endpoint=False)
    v_clean = 5.0 * np.sin(2 * np.pi * 50 * t)
    v_noisy = v_clean + 2.0 * np.sin(2 * np.pi * 250 * t)

    csv_file = tmp_path / "noisy.csv"
    out_png = tmp_path / "noisy.png"
    pd.DataFrame({"time_s": t, "voltage_V": v_noisy}).to_csv(csv_file, index=False)

    metrics = analyze_csv(str(csv_file), fs=fs, cutoff_hz=80.0, output_png=str(out_png))
    expected_rms = 5.0 / np.sqrt(2)

    assert np.isclose(metrics["rms_v"], expected_rms, rtol=0.03)
    assert metrics["snr_db"] > 6.0


def test_missing_columns_raises_value_error(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"wrong_col": [1, 2, 3]}).to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="time_s"):
        analyze_csv(str(bad_csv), fs=2000.0, cutoff_hz=80.0, output_png=str(tmp_path / "out.png"))