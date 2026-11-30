import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
from scipy.fft import rfft, rfftfreq


def analyze_csv(input_path: str, fs: float, cutoff_hz: float, output_png: str) -> dict:
    df = pd.read_csv(input_path)
    if "time_s" not in df.columns or "voltage_V" not in df.columns:
        raise ValueError("CSV must contain 'time_s' and 'voltage_V' columns.")

    t = df["time_s"].to_numpy()
    v_raw = df["voltage_V"].to_numpy()

    # Apply Butterworth low-pass filter
    sos = butter(N=4, Wn=cutoff_hz, btype="lowpass", fs=fs, output="sos")
    v_filt = sosfiltfilt(sos, v_raw)

    # Compute FFT before and after filtering
    n = len(v_raw)
    xf = rfftfreq(n, 1.0 / fs)
    yf_raw = np.abs(rfft(v_raw)) * (2.0 / n)
    yf_filt = np.abs(rfft(v_filt)) * (2.0 / n)

    # Estimate SNR improvement
    sig_power = float(np.mean(v_filt ** 2))
    noise_power = float(np.mean((v_raw - v_filt) ** 2))
    snr_db = float(10.0 * np.log10(sig_power / max(noise_power, 1e-12)))
    rms_v = float(np.sqrt(sig_power))

    print(f"File: {input_path} | Samples: {n} | Cutoff: {cutoff_hz} Hz")
    print(f"Filtered RMS Voltage: {rms_v:.3f} V | Estimated SNR: {snr_db:.2f} dB")

    # Plot Time & Frequency Comparison
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))
    ax1.plot(t * 1000, v_raw, label="Raw Signal", alpha=0.5)
    ax1.plot(t * 1000, v_filt, label=f"Filtered (< {cutoff_hz} Hz)", linewidth=2, color="tab:green")
    ax1.set_title(f"Time-Domain Diagnostic ({input_path})")
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Voltage (V)")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(xf, yf_raw, label="Raw Spectrum", alpha=0.6)
    ax2.plot(xf, yf_filt, label="Filtered Spectrum", linewidth=1.8, color="tab:red")
    ax2.set_xlim(0, min(fs / 2, 400))
    ax2.set_title(f"FFT Spectrum Comparison (Estimated SNR: {snr_db:.2f} dB)")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Magnitude (V)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_png, dpi=150)
    plt.close(fig)
    print(f"Saved diagnostic report to: {output_png}")

    return {"rms_v": rms_v, "snr_db": snr_db, "samples": n}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated ECE Waveform & Spectrum Diagnostic CLI"
    )
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--fs", type=float, default=2000.0, help="Sampling frequency in Hz (default: 2000)")
    parser.add_argument("--cutoff", type=float, default=80.0, help="Low-pass filter cutoff in Hz (default: 80)")
    parser.add_argument("--output", default="cli_report.png", help="Output PNG filename")
    args = parser.parse_args()

    analyze_csv(args.input, args.fs, args.cutoff, args.output)


if __name__ == "__main__":
    main()
    