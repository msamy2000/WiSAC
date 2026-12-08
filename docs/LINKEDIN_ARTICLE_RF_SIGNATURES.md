# What Does a Robot Vacuum Look Like in 2.4 GHz Wi-Fi? Comparing Real Indoor RF Signatures 📡🤖

In my last post, I shared **WiSAC**—a local Wi-Fi Integrated Sensing & Communication (ISAC) Command Center adapting **NVIDIA Aerial™ ISAC SDK** radar DSP to a **$5 Espressif ESP32-C6** and an **Apple Silicon MacBook**.

Once the 3-node multistatic mesh was live, the obvious next question was: *what do real indoor objects actually look like in 2.4 GHz Wi-Fi Range-Doppler space?* Specifically, can a single-antenna Wi-Fi sniffer tell the difference between an **empty room**, a **walking adult**, and a **roaming robot vacuum**—with zero cameras?

To find out, I compared three real Fusion-Layer CSI sessions recorded in my living room (`968` CPIs of **Empty Room**, `384` CPIs of **Adult Walking**, and `16,119` CPIs of a **Robot Vacuum** cleaning an empty room).

![WiSAC RF Signature Comparison: Empty Room vs. Adult Walking vs. Robot Vacuum](../assets/rf_signature_comparison.png)

---

## Reading the RF Physics (Not Just Raw Amplitude)

Because each Range-Doppler frame is normalized relative to its own median noise floor (to cancel out Wi-Fi AGC gain steps), comparing raw pixel brightness can be misleading. Instead, aligning every session to its own high-Doppler noise floor (`1.8–2.9 m/s`) reveals three unmistakable physical signatures:

| RF Signature Metric | Empty Room (`968` CPIs) | Robot Vacuum (`16,119` CPIs) | Adult Walking (`384` CPIs) |
|---|---:|---:|---:|
| **Motion-Band Mean Lift** (`0.1–0.7 m/s`) | `+0.0019` | `+0.0178` (**9.4×** Empty) | `+0.0539` (**28×** Empty, **3.0×** Vacuum) |
| **90th-Pct Peak Lift** (`0.1–0.7 m/s`) | `+0.0202` | `+0.0285` | **`+0.1570`** (**5.5×** Vacuum, **7.8×** Empty) |
| **Near-Range Torso Lift** (`0–25 m`) | `+0.0023` | `+0.0146` | **`+0.0668`** (**4.6×** Vacuum) |
| **Low-Speed / Floor Ratio** | `1.006×` | `1.062×` | **`1.187×`** |
| **8-CPI Temporal Volatility (`std_8`)** | `0.0489` | **`0.0552`** (highest) | `0.0541` |

### 1. Empty Room — Flat Near-Zero Floor
With nobody moving in the room, the near-zero Doppler band (`0.1–0.7 m/s`) sits completely flat (`+0.0019` mean lift, `1.006×` low-speed/floor ratio) with the lowest 8-CPI temporal volatility (`0.0489`).

### 2. Adult Walking — Broadband Torso & Limb Doppler Dome
A ~1.75 m water-rich human body has a large 2.4 GHz Radar Cross-Section (RCS), and bipedal gait (torso + swinging arms/legs) creates a bright, broadband Doppler dome hugging `±0.1 to ±0.8 m/s` across the room's bistatic Fresnel ellipses (`+0.1570` peak lift — **5.5×** stronger than the robot vacuum).

![Adult Walking Path Estimate in Room 1](../assets/walking_path_estimate.png)

### 3. Robot Vacuum — Tiny RCS, Highest Sustained Temporal Volatility
A 9 cm-tall plastic chassis has a much smaller 2.4 GHz RCS than a human body, so its Doppler amplitude is subtle—a low-speed shoulder (`+0.0178` mean lift) rather than a bright dome. Yet because it continuously roams, turns, and sweeps across the floor, its **8-CPI temporal volatility (`0.0552`)** stays persistently elevated—higher than even the walking clip.

That is exactly why adding a **NeuralMTI-inspired 8-CPI temporal stack (`[current, mean_8, std_8]`)** to our Apple Silicon MPS CNN makes separating small floor-level movers from an empty room dramatically easier.

![Robot Vacuum Route Tracked Across Room 1](../assets/robot_vacuum_route.png)

---

## The Honest Engineering Catch: Spotting a Hardware Shortcut Before the ML Model Does

Plotting the floor-aligned Doppler profiles also caught something a black-box accuracy number would have hidden: **two sharp symmetric spurs at `±1.50 m/s`** in the *Empty Room* recording.

Checking the clip metadata explained it immediately: the `EMPTY` clip was recorded with a different active TX link mix than the `WALKING` and `ROBOT_VACUUM` clips, introducing a periodic-beacon harmonic spur. If you train a classifier without inspecting the RF spectrum first, a neural network will happily cheat by using that `±1.50 m/s` spur to recognize "Empty" instead of learning true motion physics.

**The takeaway:** In RF sensing, visualizing the Range-Doppler and Doppler spectral profiles is non-negotiable—and keeping the exact same active TX mesh configuration across every recorded class is just as important as the model architecture itself.

🔗 **Full code, DSP pipeline & Command Center:** https://github.com/msamy2000/WiSAC

#ISAC #WiSAC #WiFiSensing #RFEngineering #SignalProcessing #RadarDSP #EdgeAI #AppleSilicon #ESP32 #MachineLearning #6G
