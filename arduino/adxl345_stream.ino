#include <SPI.h>
//collecting sensor data (keep open while using sensor in python)
// Wiring (SPI): SCL->13, SDO->12, SDA->11, CS->10, VCC->3.3V, GND->GND
// Streams "x,y,z" raw counts, one line per sample, 800 samples/second.
// Serial speed: 250000 baud (the Python script uses the same value).

const uint8_t CS_PIN = 10;
const unsigned long SAMPLE_US = 1250;   // 800 Hz
unsigned long nextSample;

void writeReg(uint8_t reg, uint8_t val) {
  digitalWrite(CS_PIN, LOW);
  SPI.transfer(reg);
  SPI.transfer(val);
  digitalWrite(CS_PIN, HIGH);
}

uint8_t readReg(uint8_t reg) {
  digitalWrite(CS_PIN, LOW);
  SPI.transfer(reg | 0x80);
  uint8_t v = SPI.transfer(0);
  digitalWrite(CS_PIN, HIGH);
  return v;
}

void setup() {
  Serial.begin(250000);
  pinMode(CS_PIN, OUTPUT);
  digitalWrite(CS_PIN, HIGH);
  SPI.begin();
  SPI.beginTransaction(SPISettings(2000000, MSBFIRST, SPI_MODE3));
  delay(10);

  if (readReg(0x00) != 0xE5) {
    Serial.println(F("ADXL345 not found"));
    while (1) {}
  }
  writeReg(0x31, 0x08);   // full resolution, +/-2 g (256 counts per g)
  writeReg(0x2C, 0x0D);   // 800 Hz output data rate
  writeReg(0x2D, 0x08);   // measure mode

  Serial.println(F("READY"));
  nextSample = micros();
}

void loop() {
  if ((long)(micros() - nextSample) < 0) return;
  nextSample += SAMPLE_US;

  uint8_t b[6];
  digitalWrite(CS_PIN, LOW);
  SPI.transfer(0x32 | 0xC0);              // burst read X, Y, Z
  for (uint8_t i = 0; i < 6; i++) b[i] = SPI.transfer(0);
  digitalWrite(CS_PIN, HIGH);

  int16_t x = (int16_t)((b[1] << 8) | b[0]);
  int16_t y = (int16_t)((b[3] << 8) | b[2]);
  int16_t z = (int16_t)((b[5] << 8) | b[4]);

  Serial.print(x); Serial.print(',');
  Serial.print(y); Serial.print(',');
  Serial.println(z);
}
