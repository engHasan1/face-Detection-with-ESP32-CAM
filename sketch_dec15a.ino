#include "esp_camera.h"
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>

// ===== WiFi Settings =====
const char* ssid = "WİFİ Name";
const char* password = "WİFİ Password";

// ===== Server Address =====
const char* serverName = "LAPTOP OR PC IP ADDRESS:5000/predict";

// ===== Motion Sensor =====
#define PIR_PIN 13

// ===== LEDs =====
#define LED_GREEN 12
#define LED_RED   14

void blinkLed(int pin, int ms = 2000) {
  digitalWrite(pin, HIGH);
  delay(ms);
  digitalWrite(pin, LOW);
}

// ===== Camera Settings (AI Thinker ESP32-CAM) =====
#define PWDN_GPIO_NUM 32
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 0
#define SIOD_GPIO_NUM 26
#define SIOC_GPIO_NUM 27
#define Y9_GPIO_NUM 35
#define Y8_GPIO_NUM 34
#define Y7_GPIO_NUM 39
#define Y6_GPIO_NUM 36
#define Y5_GPIO_NUM 21
#define Y4_GPIO_NUM 19
#define Y3_GPIO_NUM 18
#define Y2_GPIO_NUM 5
#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM 23
#define PCLK_GPIO_NUM 22

// ===== Send Image and Receive Response =====
void captureAndSendPhoto() {
  camera_fb_t *fb = esp_camera_fb_get();

  if (!fb) {
    Serial.println("❌ Failed to capture image");
    blinkLed(LED_RED, 2000);
    return;
  }

  Serial.println("✅ Image captured successfully");
  Serial.printf("📦 Image size: %d bytes\n", fb->len);

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("❌ Not connected to WiFi");
    esp_camera_fb_return(fb);
    blinkLed(LED_RED, 2000);
    return;
  }

  HTTPClient http;
  http.begin(serverName);
  http.addHeader("Content-Type", "image/jpeg");
  http.setTimeout(20000); // 20 seconds (DeepFace may take time)

  Serial.println("📤 Sending image to server...");
  int httpResponseCode = http.POST(fb->buf, fb->len);

  if (httpResponseCode > 0) {
    String response = http.getString();
    Serial.printf("✅ Sent! HTTP: %d\n", httpResponseCode);
    Serial.println("🧾 Server response: " + response);

    // ===== Parse JSON =====
    DynamicJsonDocument doc(2048);
    DeserializationError err = deserializeJson(doc, response);

    if (err) {
      Serial.print("❌ Error parsing JSON: ");
      Serial.println(err.c_str());
      blinkLed(LED_RED, 2000);
    } else {
      // Better to rely on "led" or "recognized"
      const char* led = doc["led"] | "red";
      bool recognized = doc["recognized"] | false;
      const char* name = doc["result"]["best_name"] | "Unknown";

      Serial.printf("🎯 recognized=%s | led=%s | name=%s\n",
                    recognized ? "true" : "false", led, name);

      if (strcmp(led, "green") == 0) {
        blinkLed(LED_GREEN, 2000);
      } else {
        blinkLed(LED_RED, 2000);
      }
    }

  } else {
    Serial.printf("❌ Error sending: %s\n", http.errorToString(httpResponseCode).c_str());
    blinkLed(LED_RED, 2000);
  }

  http.end();
  esp_camera_fb_return(fb);
}

// ===== Initial Setup =====
void setup() {
  Serial.begin(115200);
  Serial.println("\n🚀 Starting ESP32-CAM...");

  pinMode(PIR_PIN, INPUT);

  pinMode(LED_GREEN, OUTPUT);
  pinMode(LED_RED, OUTPUT);
  digitalWrite(LED_GREEN, LOW);
  digitalWrite(LED_RED, LOW);

  // Connect to WiFi
  WiFi.begin(ssid, password);
  Serial.print("📡 Connecting to network");

  while (WiFi.status() != WL_CONNECTED) {
    Serial.print(".");
    delay(500);
  }

  Serial.println("\n✅ Connected to network!");
  Serial.print("📍 ESP32-CAM IP: ");
  Serial.println(WiFi.localIP());

  // Camera setup
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  if (psramFound()) {
    config.frame_size = FRAMESIZE_SVGA; // 800x600
    config.jpeg_quality = 10;
    config.fb_count = 2;
  } else {
    config.frame_size = FRAMESIZE_VGA; // 640x480
    config.jpeg_quality = 12;
    config.fb_count = 1;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("❌ Failed to start camera, error code: 0x%x\n", err);
    blinkLed(LED_RED, 2000);
    return;
  }

  sensor_t *s = esp_camera_sensor_get();
  s->set_brightness(s, 0);
  s->set_contrast(s, 0);
  s->set_saturation(s, 0);

  Serial.println("✅ Camera ready!");
  Serial.println("👀 Waiting for motion detection...\n");
}

// ===== Main Loop =====
void loop() {
  int motion = digitalRead(PIR_PIN);

  if (motion == HIGH) {
    Serial.println("\n🚨 Motion detected!");
    captureAndSendPhoto();
    delay(3000); // Prevent rapid repetition
  }

  delay(100);
}
