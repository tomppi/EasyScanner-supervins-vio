// EasyScanner USB-Serial Laser Switch for Arduino Nano (CH340, 9600 baud)
// Hardware: PN2222 / S8050 NPN low-side switch on Laser (-) wire
//   D2 -> 220 Ohm -> Base
//   Base -> 10 kOhm -> GND (safe default: laser OFF on boot/reset)
//   Emitter -> GND, Collector -> Laser (-), Laser (+) -> Nano 5V

const int LASER_PIN = 2;
const int ON_LEVEL  = HIGH;
const int OFF_LEVEL = LOW;

// Also mirror state on Nano built-in LED (D13) so you can visually verify ON/OFF even without laser!
const int LED_PIN = LED_BUILTIN;

void setLaser(bool on) {
  digitalWrite(LASER_PIN, on ? ON_LEVEL : OFF_LEVEL);
  digitalWrite(LED_PIN, on ? HIGH : LOW);
}

void setup() {
  pinMode(LASER_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  setLaser(false);  // Safe default: OFF on boot
  Serial.begin(9600);
}

void loop() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '1') {
      setLaser(true);
      Serial.write('1');
    } else if (c == '0') {
      setLaser(false);
      Serial.write('0');
    } else if (c == '?') {
      Serial.write(digitalRead(LASER_PIN) == ON_LEVEL ? '1' : '0');
    }
  }
}
