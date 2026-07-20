import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os  # Tambahan: Digunakan untuk handle lokasi file otomatis

print("=========================================")
print("=== AI PLAYLIST AUDIO FOCUS CLASSIFIER ===")
print("=========================================\n")

# --- PERBAIKAN DIRECTORY PATH ---
# Mengambil path folder tempat script ini berada secara otomatis
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "Data_Musik.csv")

# 1. Membaca dataset musik menggunakan Pandas
df = pd.read_csv(csv_path)

# 2. Aturan Klasifikasi AI (Rule-Based Machine Learning)
# Aturan: Jika musik adalah Instrumental (ya) DAN Tempo di bawah atau sama dengan 110 BPM
kondisi_fokus = (df['Instrumental'] == 'ya') & (df['Tempo_BPM'] <= 110)

# Menerapkan fungsi np.where untuk membuat keputusan label otomatis
df['Kategori'] = np.where(kondisi_fokus, "Musik Fokus Tinggi", "Distraksi Tinggi")

# 3. Menampilkan tabel hasil prediksi ke terminal
print("Tabel Hasil Klasifikasi Playlist:")
print(df.to_string())
print("\n-----------------------------------------")

# 4. Rekapitulasi Statistik menggunakan NumPy/Pandas
total_fokus = int(np.sum(df['Kategori'] == "Musik Fokus Tinggi"))
total_distraksi = int(np.sum(df['Kategori'] == "Distraksi Tinggi"))
rata_tempo = df['Tempo_BPM'].mean()

print("=== LAPORAN EVALUASI PLAYLIST ===")
print(f"Total Lagu Musik Fokus Tinggi : {total_fokus} Lagu")
print(f"Total Lagu Distraksi Tinggi   : {total_distraksi} Lagu")
print(f"Rata-rata Tempo Musik Kelas   : {rata_tempo:.1f} BPM")
print("-----------------------------------------")

# --- PERBAIKAN FOLDER OUTPUT ---
# Membuat folder 'output' otomatis jika belum ada agar tidak error saat save data
output_dir = os.path.join(BASE_DIR, "output")
os.makedirs(output_dir, exist_ok=True)

# 5. Perekaman Data: Menyimpan hasil akhir ke folder output
output_csv = os.path.join(output_dir, "hasil_klasifikasi_musik.csv")
df.to_csv(output_csv, index=False)
print(f"[SUKSES] Hasil akhir berhasil disimpan di folder: {output_csv}")

# 6. Visual EDA: Membuat Grafik Batang Jumlah Kategori Musik
plt.figure(figsize=(6,4))
df['Kategori'].value_counts().plot(kind='bar', color=['blue', 'red'])
plt.title('Sebaran Kategori Musik Peneman Nugas')
plt.xlabel('Kategori')
plt.ylabel('Jumlah Lagu')
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Menyimpan grafik secara otomatis ke folder output sesuai syarat asdos
output_png = os.path.join(output_dir, "grafik_eda_musik.png")
plt.savefig(output_png, bbox_inches='tight')
print(f"[SUKSES] Grafik visual EDA berhasil disimpan di folder: {output_png}")