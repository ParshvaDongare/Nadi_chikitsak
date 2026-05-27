import csv
import math
import random
import os

output_path = r"d:\Nadi 2\dataset.csv"

# Config
sample_rate = 40  # Hz
duration = 60     # seconds
total_samples = sample_rate * duration

base_v, base_p, base_k = 55000, 52000, 48000
hr_hz = 1.25

with open(output_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["time (s)", "vata", "pitta", "kapha", "temp"])
    
    for i in range(total_samples):
        t = i / sample_rate
        # Add pure sine wave combined with some noise
        ac_v = math.sin(2 * math.pi * hr_hz * t) * 400
        ac_p = math.sin(2 * math.pi * hr_hz * t + 0.1) * 350
        ac_k = math.sin(2 * math.pi * hr_hz * t + 0.2) * 200
        
        noise = lambda: (random.random() - 0.5) * 50
        
        v = round(base_v + ac_v + noise())
        p = round(base_p + ac_p + noise())
        k = round(base_k + ac_k + noise())
        temp = round(36.5 + math.sin(t / 10) * 0.2, 2)
        
        writer.writerow([round(t, 3), v, p, k, temp])

print(f"Dataset generated at {output_path}")
