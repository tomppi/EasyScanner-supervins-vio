# DIY Phone-Powered USB Laser Switch (Arduino Nano)

Control your 5 V line laser directly from EasyScanner (`LASER: ON` / `LASER: OFF` HUD pill) and power both the Arduino Nano and laser straight from your Android phone's USB-C port via an OTG cable — with **automatic laser shut-off** whenever you pause, lock, or close the app.

![Arduino Nano and Laser USB Switch Breadboard Wiring Guide](nano_laser_breadboard_guide.png)

## Parts List (Standard Arduino Starter Kit)

- **1 × Arduino Nano** (CH340, FTDI, CP210x, or official CDC-ACM — all supported out of the box by `UsbLaserSwitch.kt`)
- **1 × NPN Transistor:** `PN2222` / `2N2222` or `S8050` (rated `600–700 mA` — **do not** use a `100 mA` `BC547` on the main laser power wire)
- **1 × `220 Ω` resistor** (`D2 → Base`: 5-band blue `Red–Red–Black–Black–Brown`, or 4-band tan `Red–Red–Brown–Gold`)
- **1 × `10 kΩ` resistor** (`Base → GND` boot pull-down: 5-band blue `Brown–Black–Black–Red–Brown`, or 4-band tan `Brown–Black–Orange–Gold`)
- **1 × USB-C to USB-A OTG adapter** (or USB-C-to-C cable for USB-C Nanos)
- **1 × 5 V line laser module** drawing **`≤ 300 mA`** at `5 V` *(keeps total Nano + laser draw comfortably under a phone's `500 mA` USB-OTG limit)*
- Small breadboard (or solder directly inline inside heat-shrink) + 1 black jumper wire

## Wiring Summary (Small Breadboard)

Place the Arduino Nano straddling the center trench with the **USB connector at the top**, left pins in column **`c` (rows `1–15`)**, right pins in column **`g` (rows `1–15`)**:

| Component | From | To | Notes |
|---|---|---|---|
| **PN2222 / S8050 NPN** | `g19` (`E`), `g20` (`B`), `g21` (`C`) | — | **Flat printed face pointing LEFT** (toward center trench): Top=`E`, Mid=`B`, Bottom=`C` |
| **Black jumper wire** | `h12` (Nano `GND`) | `h19` (Transistor `E`) | Common ground |
| **`220 Ω` resistor** | `i11` (Nano `D2`) | `i20` (Transistor `B`) | Drives NPN cleanly into saturation |
| **`10 kΩ` resistor** | `j19` (Transistor `E` / `GND`) | `j20` (Transistor `B`) | Guarantees laser stays **OFF** during boot/reset |
| **Laser Red `+` wire** | `a12` (Nano `5V`) | Laser `+5 V` | Left `a12–e12` is isolated from right `f12–j12` (`GND`) across the trench |
| **Laser Black `-` wire** | `i21` (Transistor `C`) | Laser `-` | Low-side switched ground |

> **Using a separate wall power adapter instead of phone USB power?**
> Never tie an external wall adapter's `+5 V` to the Nano's `5V` pin. Connect the wall adapter's `+5 V` only to the Laser Red `+` wire, and connect **only `GND` (`-`)** between the wall adapter and the Nano (or use an isolated `5 V` relay such as `SRD-05VDC-SL-C` driven via `PN2222` + `1N4007` flyback diode).

## Flashing the Arduino Nano

1. Open [`laser_switch/laser_switch.ino`](laser_switch/laser_switch.ino) in **Arduino IDE** (PC) or **ArduinoDroid** (Android).
2. Select **Board: `Arduino Nano`** (ATmega328P; try *Old Bootloader* if a clone Nano fails to sync).
3. Upload to the Nano.
4. *(Optional PC test)* Open **Serial Monitor** at **`9600` baud**:
   - Send `1` → replies `1`, Nano `L` LED (`D13`) + laser turn **ON**
   - Send `0` → replies `0`, Nano `L` LED + laser turn **OFF**
   - Send `?` → replies current state (`1` or `0`)

## Using in EasyScanner (`v1.5.46+`)

1. Plug the flashed Nano + laser into your Android phone via USB-C OTG.
2. Open **EasyScanner** and tap **Allow** on Android's USB permission prompt.
3. A **`LASER: OFF`** pill automatically appears in the top-right HUD stack:
   - Tap **`LASER: OFF`** → glows red **`LASER: ON`** (`< 5 ms` switch latency).
   - Tap **`LASER: ON`** → switches **`LASER: OFF`**.
   - Closing, locking, or backgrounding EasyScanner automatically sends `'0'` to shut the laser **OFF**.
