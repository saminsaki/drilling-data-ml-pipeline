import numpy as np
import pandas as pd

# ======================================================
# 1) ثابت‌ها
# ======================================================
TOTAL_SECONDS = 15_552_000     # 6 months @ 1 Hz
DEPTH_MAX = 3000               # meters

ROP_AVG = 12                   # m/hr
m_per_sec = ROP_AVG / 3600

# ======================================================
# 2) تعریف سازندهای ایران
# ======================================================
formations = [
    ("Gachsaran",     0,  400,  "Anhydrite/Shale",   "Water"),
    ("Asmari",       400, 1100, "Limestone/Dolomite","Oil"),
    ("Pabdeh",      1100, 1700, "Shale",             "Oil"),
    ("Kazhdumi",    1700, 2300, "Shale/Limestone",   "Oil/Gas"),
    ("Dahram",      2300, 3000, "Carbonate",         "Gas")
]

def get_formation(depth):
    for f, d1, d2, lith, fluid in formations:
        if d1 <= depth < d2:
            return f, lith, fluid
    return "Unknown", "Unknown", "Unknown"

# ======================================================
# 3) تابع تولید دیتاست در CHUNKها
# ======================================================
def generate_chunk(start_sec, end_sec, filename):

    size = end_sec - start_sec
    seconds = np.arange(start_sec, end_sec)

    # زمان
    time = pd.date_range("2026-01-01", periods=size, freq="1S")

    # عمق
    depth = seconds * m_per_sec
    depth = np.clip(depth, 0, DEPTH_MAX)

    # داده‌های حفاری
    data = {
        "time": time,
        "depth": depth,
        "ROP": np.random.normal(ROP_AVG, 1.5, size),
        "WOB": np.random.normal(120, 10, size),
        "Torque": np.random.normal(8, 1, size),
        "RPM": np.random.normal(120, 5, size),
        "SPP": np.random.normal(3200, 150, size),
        "Flow_In": np.random.normal(800, 10, size),
        "Flow_Out": np.random.normal(790, 10, size),
        "Hook_Load": np.random.normal(160, 5, size),
        "Block_Position": np.random.normal(30, 2, size),
        "DLS": np.random.normal(1.5, 0.3, size),
    }

    # داده‌های MWD
    data.update({
        "Inclination": np.random.normal(5, 1, size),
        "Azimuth": np.random.normal(90, 2, size),
        "Toolface": np.random.normal(180, 5, size),
        "Gravity_Toolface": np.random.normal(179, 5, size),
        "Shock": np.random.normal(2, 0.5, size),
        "Vibration": np.random.normal(3, 0.7, size),
        "Downhole_Temp": np.random.normal(85, 5, size),
        "Downhole_Pressure": np.random.normal(5000, 200, size),
        "GR_MWD": np.random.normal(65, 10, size),
        "Res_Short": np.random.normal(5, 0.5, size),
        "Res_Medium": np.random.normal(10, 1, size),
        "Res_Deep": np.random.normal(15, 2, size),
    })

    # داده‌های LWD
    data.update({
        "RHOB": np.random.normal(2.45, 0.05, size),
        "NPHI": np.random.normal(0.25, 0.02, size),
        "PEF": np.random.normal(3.2, 0.1, size),
        "DT": np.random.normal(75, 2, size),
        "CALI": np.random.normal(8.5, 0.5, size),
        "LLD": np.random.normal(18, 3, size),
        "LLM": np.random.normal(12, 2, size),
        "LLS": np.random.normal(6, 1, size),
        "Density_Porosity": np.random.normal(0.20, 0.02, size),
        "ND_Separation": np.random.normal(0.05, 0.01, size),
        "Sigma": np.random.normal(10, 1, size),
        "LWD_Formation_Pressure": np.random.normal(5500, 150, size)
    })

    # داده‌های سازندی
    f_name, lith, fluid = [], [], []
    for d in depth:
        f, li, fl = get_formation(d)
        f_name.append(f)
        lith.append(li)
        fluid.append(fl)

    data["Formation"] = f_name
    data["Lithology"] = lith
    data["Fluid"] = fluid

    # تولید DataFrame
    df = pd.DataFrame(data)

    df.to_csv(filename, index=False)
    print(f"Saved: {filename}")


# ======================================================
# 4) اجرای تولید دیتاست کامل 6 ماهه
# ======================================================
# مثال: در 16 فایل یک میلیون ردیفی
CHUNK = 1_000_000
for i in range(0, TOTAL_SECONDS, CHUNK):
    generate_chunk(
        start_sec=i,
        end_sec=min(i+CHUNK, TOTAL_SECONDS),
        filename=f"dataset_chunk_{i//CHUNK}.csv"
    )

# ======================================================
# 5) تولید فایل داده‌های تاریخچه‌ای
# ======================================================
historical = pd.DataFrame({
    "Formation": ["Gachsaran","Asmari","Pabdeh","Kazhdumi","Dahram"],
    "Depth_From": [0,400,1100,1700,2300],
    "Depth_To":   [400,1100,1700,2300,3000],
    "Lithology": ["Anhydrite/Shale","Limestone/Dolomite","Shale","Shale/Limestone","Carbonate"],
    "Porosity":[0.02,0.12,0.06,0.08,0.07],
    "Permeability":[0.1,25,0.5,3,5],
    "Fluid":["Water","Oil","Oil","Oil/Gas","Gas"]
})
historical.to_csv("Historical_Data.csv", index=False)
print("Saved: Historical_Data.csv")
