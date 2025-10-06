import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import detrend
from scipy.ndimage import gaussian_filter

# 1️⃣ Load the GPR data
df = pd.read_csv("CMU-GPR-Dataset/Sequences with ground truth positions/1613063428-0-gates_g-cmu-gpr/gpr_meas.csv")

# 2️⃣ Extract amplitude columns only (ignore Time[s])
amp_cols = [c for c in df.columns if "Amp" in c]
gpr_data = df[amp_cols].to_numpy().T  # transpose so rows=depth, cols=traces

# 3️⃣ (Optional) Preprocessing for clarity
# Remove DC offset and background noise
gpr_data = detrend(gpr_data, axis=0, type='constant')
gpr_data = gpr_data - np.mean(gpr_data, axis=1, keepdims=True)
gpr_data = gaussian_filter(gpr_data, sigma=1)

# 4️⃣ Plot the radargram
plt.figure(figsize=(12, 6))
plt.imshow(gpr_data, cmap="gray", aspect="auto", interpolation="bilinear")
plt.gca().invert_yaxis()
plt.title("2D GPR Subsurface Image (Radargram)")
plt.xlabel("Trace Number (Distance Along Ground)")
plt.ylabel("Depth / Time Sample")
plt.colorbar(label="Reflection Amplitude")
plt.savefig("CMU-GPR-Dataset/2D Mapping/output/radargram.png", dpi=300)
plt.show()
