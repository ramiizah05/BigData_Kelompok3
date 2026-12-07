"""
==============================================================================
JALANKAN DASHBOARD STREAMLIT DI COLAB — satu sel, tanpa signup
Kelompok 3 - Analitik Big Data UNSRI 2026
==============================================================================
Prasyarat:
  1. analisis_fraud_kelompok3.py sudah dijalankan sampai selesai.
  2. File app.py sudah di-upload ke BASE_DIR (sejajar dengan 05_dashboard_data/).
==============================================================================
"""

import os, subprocess, sys, time, urllib.request, re

# ─── Mount Drive bila belum ─────────────────────────────────────────────
try:
    from google.colab import drive
    if not os.path.ismount("/content/drive"):
        drive.mount("/content/drive")
except ImportError:
    pass

# ─── Sesuaikan path proyek Anda di sini ─────────────────────────────────
BASE_DIR = "/content/drive/MyDrive/BigData_Kelompok3"
APP_PATH = os.path.join(BASE_DIR, "app.py")

# ─── Validasi ───────────────────────────────────────────────────────────
assert os.path.exists(APP_PATH), f"app.py tidak ada di {APP_PATH} — upload dulu."
assert os.path.isdir(os.path.join(BASE_DIR, "05_dashboard_data")), \
    "Folder 05_dashboard_data belum ada — jalankan skrip analisis dulu."

# ─── Install dependensi ─────────────────────────────────────────────────
print("⏳ Install streamlit + localtunnel …")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "streamlit"], check=True)
subprocess.run("npm install -g localtunnel".split(), check=False,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# ─── Matikan sisa proses sebelumnya ─────────────────────────────────────
for p in ["streamlit", "lt --port"]:
    subprocess.run(["pkill", "-f", p], check=False)
time.sleep(1)

# ─── Jalankan Streamlit di background ───────────────────────────────────
os.environ["BASE_DIR"] = BASE_DIR
log_s = "/content/streamlit.log"
subprocess.Popen(
    ["streamlit", "run", APP_PATH,
     "--server.port", "8501", "--server.headless", "true",
     "--server.enableCORS", "false", "--browser.gatherUsageStats", "false"],
    stdout=open(log_s, "w"), stderr=subprocess.STDOUT,
)
print("⏳ Menunggu Streamlit siap di port 8501 …")
for _ in range(30):
    time.sleep(1)
    try:
        urllib.request.urlopen("http://localhost:8501", timeout=1)
        print("✓ Streamlit berjalan."); break
    except Exception:
        pass
else:
    print("⚠ Streamlit belum merespons. Cek:", log_s); raise SystemExit

# ─── Buka tunnel publik via localtunnel ─────────────────────────────────
log_t = "/content/localtunnel.log"
subprocess.Popen(["lt", "--port", "8501"], stdout=open(log_t, "w"),
                 stderr=subprocess.STDOUT)
print("⏳ Membuka tunnel publik …")
url = None
for _ in range(20):
    time.sleep(1)
    try:
        m = re.search(r"https://[a-z0-9\-]+\.loca\.lt", open(log_t).read())
        if m: url = m.group(0); break
    except FileNotFoundError:
        pass

# ─── Password gate localtunnel = IP publik Colab ────────────────────────
ip = urllib.request.urlopen("https://ipv4.icanhazip.com", timeout=5).read().decode().strip()

print("\n" + "=" * 70)
if url:
    print(f"🔗 DASHBOARD : {url}")
    print(f"🔑 PASSWORD  : {ip}")
    print()
    print("   Klik link → muncul halaman 'friendly reminder' → klik 'Click to Continue'")
    print(f"   → tempel password {ip} → dashboard terbuka.")
else:
    print("⚠ Gagal dapat URL localtunnel. Coba Cloudflare sebagai alternatif:")
    print("   !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared")
    print("   !cloudflared tunnel --url http://localhost:8501")
print("=" * 70)
