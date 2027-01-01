from pathlib import Path
import numpy as np
import pandas as pd


def analyze_cpu_csv(csv_path: str = "results/raw/correlation_cpu.csv", out_path: str = "results/processed/scaling_cpu.csv"):
    p_in = Path(csv_path)
    p_out = Path(out_path)
    p_out.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(p_in)
    # Ambil hanya fase pengukuran utama (dukung nama kolom 'phase' = 'measured' atau 'run')
    m = df[df["phase"].isin(["measured", "run"])].copy()

    # Normalisasi nama kolom jika berasal dari format correlation_cpu.csv
    time_col = "time_ms" if "time_ms" in m.columns else "ms"
    thr_col = "threads" if "threads" in m.columns else "p"

    med = m.groupby(["N", "method", thr_col])[time_col].median().reset_index()

    rows = []
    for n, g in med.groupby("N"):
        seq_rows = g[g["method"].isin(["seq_numba", "loop", "numpy"])]
        t_seq = seq_rows[time_col].min()

        par_rows = g[g["method"].isin(["numba_prange", "par"])].sort_values(thr_col)
        if par_rows.empty:
            continue
        t_par1 = par_rows[par_rows[thr_col] == 1][time_col].iloc[0]

        for _, r in par_rows.iterrows():
            p = int(r[thr_col])
            tp = float(r[time_col])
            s_abs = t_seq / tp
            s_rel = t_par1 / tp
            e_abs = s_abs / p
            e_rel = s_rel / p
            kf = ((1.0 / s_rel) - (1.0 / p)) / (1.0 - (1.0 / p)) if p > 1 else np.nan

            rows.append({
                "N": int(n),
                "threads": p,
                "median_ms": round(tp, 4),
                "S_abs": round(s_abs, 4),
                "S_rel": round(s_rel, 4),
                "E_abs": round(e_abs, 4),
                "E_rel": round(e_rel, 4),
                "Karp_Flatt": round(kf, 4) if not np.isnan(kf) else "",
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(p_out, index=False)
    print(f"Tersimpan -> {p_out}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    analyze_cpu_csv()