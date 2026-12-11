#include <WiFi.h>
#include "esp_camera.h"
#include "esp_http_server.h"
#include "img_converters.h"

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"

// ================= 1. CẤU HÌNH WI-FI CỤC BỘ =================
const char* WIFI_SSID     = "Chào cậu !";
const char* WIFI_PASSWORD = "chungtalabanbe";

// ================= 2. SƠ ĐỒ CHÂN CAMERA OV3660 (ESP32-S3-N16R8 CAM) =================
#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM  15
#define SIOD_GPIO_NUM  4
#define SIOC_GPIO_NUM  5
#define Y9_GPIO_NUM    16
#define Y8_GPIO_NUM    17
#define Y7_GPIO_NUM    18
#define Y6_GPIO_NUM    12
#define Y5_GPIO_NUM    10
#define Y4_GPIO_NUM    8
#define Y3_GPIO_NUM    9
#define Y2_GPIO_NUM    11
#define VSYNC_GPIO_NUM 6
#define HREF_GPIO_NUM  7
#define PCLK_GPIO_NUM  13

// ================= 3. THÔNG SỐ MÔ HÌNH AI =================
#define CAM_W             240
#define CAM_H             240
#define MODEL_INPUT_W     96
#define MODEL_INPUT_H     96
#define NUM_CLASSES       5
#define TENSOR_ARENA_SIZE (450 * 1024)
#define MAX_JPEG_SIZE     32768

const char* DISEASE_NAMES[NUM_CLASSES] = {
  "Bệnh đốm đen (Black Spot)",
  "Bệnh sương mai (Downy Mildew)",
  "Bị côn trùng / sâu hại (Insects Infected)",
  "Lá hoa hồng khỏe mạnh (Pure)",
  "Bệnh khảm lá (Mosaic)"
};

const char* CLASS_TAGS[NUM_CLASSES] = {
  "black_spot", "downy_mildew", "insects", "pure", "mosaic"
};

tflite::MicroErrorReporter micro_error_reporter;
tflite::AllOpsResolver resolver;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;
uint8_t* tensor_arena = nullptr;

// Bộ đệm PSRAM dùng chung
uint8_t* rgb_buffer       = nullptr;
uint8_t* latest_jpeg_buf  = nullptr;
uint8_t* ai_jpeg_buf      = nullptr;
uint8_t* ai_work_buf      = nullptr;

size_t   latest_jpeg_len  = 0;
size_t   ai_jpeg_len      = 0;
volatile uint32_t frame_seq = 0;
volatile bool has_ai_frame  = false;

// Trạng thái nhận diện dùng chung
// 0 = Không phải lá hoa hồng, 1 = Lá khỏe mạnh, 2 = Lá bị bệnh
int      shared_state_type = 0;
int      shared_class_id   = 3;
float    shared_conf       = 0.0f;
float    measured_cam_fps  = 0.0f;

SemaphoreHandle_t dataMutex;
httpd_handle_t web_server    = nullptr;
httpd_handle_t stream_server = nullptr;

// ================= 4. GIAO DIỆN WEB NHÚNG TRÊN ESP32-S3 =================
const char INDEX_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI Nhận Diện Bệnh Hoa Hồng (ESP32-S3)</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, sans-serif; }
    body { background: #0f172a; color: #f8fafc; display: flex; justify-content: center; padding: 16px 12px; }
    .card {
      width: 100%; max-width: 480px; background: #1e293b; border-radius: 18px;
      overflow: hidden; box-shadow: 0 12px 32px rgba(0,0,0,0.45); border: 1px solid #334155;
    }
    .header {
      background: linear-gradient(135deg, #881337, #be123c);
      padding: 18px 16px; text-align: center;
    }
    .header h1 { font-size: 18px; font-weight: 700; letter-spacing: 0.3px; margin-bottom: 6px; }
    .pill {
      display: inline-block; padding: 4px 12px; border-radius: 999px;
      font-size: 12px; font-weight: 600; background: rgba(16, 185, 129, 0.22);
      color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .stage { background: #020617; padding: 14px; display: flex; justify-content: center; }
    .cam-wrap {
      position: relative; width: 100%; max-width: 340px; aspect-ratio: 1 / 1;
      border-radius: 12px; overflow: hidden; background: #000; border: 1px solid #334155;
    }
    .cam-wrap img { width: 100%; height: 100%; object-fit: cover; display: block; }
    .reticle {
      position: absolute; inset: 14%; border: 2px dashed rgba(255, 255, 255, 0.55);
      border-radius: 12px; pointer-events: none;
    }
    .fps-badge {
      position: absolute; top: 10px; right: 10px; background: rgba(2, 6, 23, 0.82);
      color: #4ade80; font-family: monospace; font-size: 13px; font-weight: 700;
      padding: 4px 9px; border-radius: 6px; border: 1px solid rgba(74, 222, 128, 0.35);
    }
    .hint {
      position: absolute; bottom: 10px; left: 50%; transform: translateX(-50%);
      background: rgba(2, 6, 23, 0.78); color: #e2e8f0; font-size: 11px;
      padding: 4px 10px; border-radius: 999px; white-space: nowrap; pointer-events: none;
    }
    .body { padding: 18px; }
    .diag-box {
      background: #0f172a; border-left: 5px solid #64748b; border-radius: 12px;
      padding: 16px; margin-bottom: 14px; transition: all 0.2s ease;
    }
    .diag-box.healthy { border-left-color: #22c55e; background: rgba(34, 197, 94, 0.1); }
    .diag-box.disease { border-left-color: #ef4444; background: rgba(239, 68, 68, 0.1); }
    .diag-box.not-leaf { border-left-color: #94a3b8; background: rgba(148, 163, 184, 0.08); }
    .diag-label { font-size: 11px; font-weight: 700; color: #94a3b8; letter-spacing: 0.6px; margin-bottom: 6px; }
    .diag-title { font-size: 18px; font-weight: 700; color: #f8fafc; margin-bottom: 12px; line-height: 1.35; }
    .bar-track { width: 100%; height: 9px; background: #334155; border-radius: 999px; overflow: hidden; margin-bottom: 8px; }
    .bar-fill { height: 100%; width: 0%; background: #64748b; transition: width 0.2s ease; }
    .diag-box.healthy .bar-fill { background: #22c55e; }
    .diag-box.disease .bar-fill { background: #ef4444; }
    .diag-box.not-leaf .bar-fill { background: #94a3b8; }
    .conf-row { font-size: 14px; color: #cbd5e1; }
    .btn-capture {
      width: 100%; padding: 12px; border: none; border-radius: 10px;
      background: #2563eb; color: #fff; font-size: 14px; font-weight: 600;
      cursor: pointer; transition: background 0.15s;
    }
    .btn-capture:hover { background: #1d4ed8; }
    .btn-capture:active { transform: scale(0.99); }
  </style>
</head>
<body>
  <div class="card">
    <div class="header">
      <h1>NHẬN DIỆN BỆNH HOA HỒNG (ESP32-S3)</h1>
      <span class="pill">Kết nối trực tiếp nội bộ (Độ trễ thấp)</span>
    </div>

    <div class="stage">
      <div class="cam-wrap">
        <div id="fpsTag" class="fps-badge">0.0 FPS</div>
        <img id="liveCam" alt="Camera OV3660" />
        <div class="reticle"></div>
        <div class="hint">Đưa trọn lá hoa hồng vào giữa khung (15–20 cm)</div>
      </div>
    </div>

    <div class="body">
      <div id="diagBox" class="diag-box not-leaf">
        <div class="diag-label">KẾT QUẢ PHÂN TÍCH AI</div>
        <div id="diseaseTitle" class="diag-title">Đang kết nối dữ liệu AI...</div>
        <div class="bar-track"><div id="confBar" class="bar-fill"></div></div>
        <div class="conf-row">Độ tin cậy: <strong id="confVal">0.0%</strong></div>
      </div>

      <button class="btn-capture" onclick="saveTrainingImage()">
        Chụp & Lưu Ảnh Gốc Về Máy (Huấn Luyện)
      </button>
    </div>
  </div>

  <script>
    let currentTag = "sample";
    const imgEl = document.getElementById('liveCam');
    const streamUrl = `${window.location.protocol}//${window.location.hostname}:81/stream`;
    imgEl.src = streamUrl;

    imgEl.onerror = () => {
      setTimeout(() => { imgEl.src = streamUrl + '?t=' + Date.now(); }, 800);
    };

    async function pollStatus() {
      try {
        const res = await fetch('/status');
        const data = await res.json();

        document.getElementById('fpsTag').textContent = data.fps.toFixed(1) + ' FPS';
        document.getElementById('diseaseTitle').textContent = data.status;
        document.getElementById('confVal').textContent = data.confidence.toFixed(1) + '%';
        document.getElementById('confBar').style.width = Math.min(100, Math.max(0, data.confidence)) + '%';
        currentTag = data.tag || "sample";

        const box = document.getElementById('diagBox');
        box.classList.remove('healthy', 'disease', 'not-leaf');
        if (data.state === 1) {
          box.classList.add('healthy');
        } else if (data.state === 2) {
          box.classList.add('disease');
        } else {
          box.classList.add('not-leaf');
        }
      } catch (e) {}
    }

    function saveTrainingImage() {
      const link = document.createElement('a');
      link.download = `rose_${currentTag}_${Date.now()}.jpg`;
      link.href = '/capture?t=' + Date.now();
      link.click();
    }

    setInterval(pollStatus, 250);
    pollStatus();
  </script>
</body>
</html>
)rawliteral";

// ================= 5. XỬ LÝ HTTP SERVER (CỔNG 80 CHO WEB & AI, CỔNG 81 CHO VIDEO) =================
static esp_err_t index_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, INDEX_HTML, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t status_handler(httpd_req_t *req) {
  int st = 0;
  int cid = 3;
  float conf = 0.0f;
  float fps = 0.0f;

  if (xSemaphoreTake(dataMutex, 10 / portTICK_PERIOD_MS) == pdTRUE) {
    st = shared_state_type;
    cid = shared_class_id;
    conf = shared_conf;
    fps = measured_cam_fps;
    xSemaphoreGive(dataMutex);
  }

  const char* label = "Không phải lá hoa hồng (Vật thể lạ)";
  const char* tag = "not_rose";

  if (st == 1 || st == 2) {
    label = DISEASE_NAMES[cid];
    tag = CLASS_TAGS[cid];
  }

  char json[256];
  snprintf(json, sizeof(json),
           "{\"state\":%d,\"status\":\"%s\",\"confidence\":%.1f,\"fps\":%.1f,\"tag\":\"%s\"}",
           st, label, conf, fps, tag);

  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, json, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t capture_handler(httpd_req_t *req) {
  uint8_t* snap_buf = (uint8_t*)ps_malloc(MAX_JPEG_SIZE);
  if (!snap_buf) return httpd_resp_send_500(req);

  size_t snap_len = 0;
  if (xSemaphoreTake(dataMutex, 20 / portTICK_PERIOD_MS) == pdTRUE) {
    if (latest_jpeg_len > 0 && latest_jpeg_len <= MAX_JPEG_SIZE) {
      memcpy(snap_buf, latest_jpeg_buf, latest_jpeg_len);
      snap_len = latest_jpeg_len;
    }
    xSemaphoreGive(dataMutex);
  }

  if (snap_len == 0) {
    free(snap_buf);
    return httpd_resp_send_500(req);
  }

  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  esp_err_t res = httpd_resp_send(req, (const char*)snap_buf, snap_len);
  free(snap_buf);
  return res;
}

static esp_err_t stream_handler(httpd_req_t *req) {
  uint8_t* tx_buf = (uint8_t*)ps_malloc(MAX_JPEG_SIZE);
  if (!tx_buf) return httpd_resp_send_500(req);

  httpd_resp_set_type(req, "multipart/x-mixed-replace; boundary=frame");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store, no-cache, must-revalidate");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  uint32_t last_sent_seq = 0;
  char part_header[96];

  while (true) {
    if (frame_seq == last_sent_seq) {
      vTaskDelay(5 / portTICK_PERIOD_MS);
      continue;
    }

    size_t tx_len = 0;
    if (xSemaphoreTake(dataMutex, 10 / portTICK_PERIOD_MS) == pdTRUE) {
      if (latest_jpeg_len > 0 && latest_jpeg_len <= MAX_JPEG_SIZE) {
        memcpy(tx_buf, latest_jpeg_buf, latest_jpeg_len);
        tx_len = latest_jpeg_len;
        last_sent_seq = frame_seq;
      }
      xSemaphoreGive(dataMutex);
    }

    if (tx_len > 0) {
      int hlen = snprintf(part_header, sizeof(part_header),
                          "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n",
                          (unsigned int)tx_len);
      if (httpd_resp_send_chunk(req, part_header, hlen) != ESP_OK) break;
      if (httpd_resp_send_chunk(req, (const char*)tx_buf, tx_len) != ESP_OK) break;
      if (httpd_resp_send_chunk(req, "\r\n", 2) != ESP_OK) break;
    }
  }

  free(tx_buf);
  return ESP_OK;
}

void startWebServer() {
  // 1. Máy chủ cổng 80: Giao diện HTML, API trạng thái AI (/status) và chụp ảnh (/capture)
  httpd_config_t web_cfg = HTTPD_DEFAULT_CONFIG();
  web_cfg.server_port = 80;
  web_cfg.ctrl_port   = 32768;
  web_cfg.max_open_sockets = 5;
  web_cfg.stack_size  = 8192;

  if (httpd_start(&web_server, &web_cfg) == ESP_OK) {
    httpd_uri_t index_uri   = { "/",        HTTP_GET, index_handler,   NULL };
    httpd_uri_t status_uri  = { "/status",  HTTP_GET, status_handler,  NULL };
    httpd_uri_t capture_uri = { "/capture", HTTP_GET, capture_handler, NULL };

    httpd_register_uri_handler(web_server, &index_uri);
    httpd_register_uri_handler(web_server, &status_uri);
    httpd_register_uri_handler(web_server, &capture_uri);
  }

  // 2. Máy chủ cổng 81: Luồng video MJPEG tách biệt hoàn toàn để không chặn /status
  httpd_config_t stream_cfg = HTTPD_DEFAULT_CONFIG();
  stream_cfg.server_port = 81;
  stream_cfg.ctrl_port   = 32769;
  stream_cfg.max_open_sockets = 3;
  stream_cfg.stack_size  = 8192;

  if (httpd_start(&stream_server, &stream_cfg) == ESP_OK) {
    httpd_uri_t stream_uri = { "/stream", HTTP_GET, stream_handler, NULL };
    httpd_register_uri_handler(stream_server, &stream_uri);
  }

  Serial.println("Đã khởi động Web Server (80) & Stream Server (81)!");
}

// ================= 6. BỘ LỌC NHẬN DIỆN VẬT THỂ KHÔNG PHẢI LÁ HOA HỒNG =================
// Kiểm tra tỷ lệ sắc tố thực vật (xanh lá, vàng úa, nâu đốm bệnh) trong vùng khung ngắm trung tâm
float computeLeafPixelRatio(const uint8_t* bgr_buf, int w, int h) {
  int x_start = w / 5;
  int x_end   = (w * 4) / 5;
  int y_start = h / 5;
  int y_end   = (h * 4) / 5;

  int total_px = 0;
  int leaf_px  = 0;

  for (int y = y_start; y < y_end; y += 2) {
    for (int x = x_start; x < x_end; x += 2) {
      int idx = (y * w + x) * 3;
      int b = bgr_buf[idx];
      int g = bgr_buf[idx + 1];
      int r = bgr_buf[idx + 2];

      int max_c = max(r, max(g, b));
      int min_c = min(r, min(g, b));
      int sat   = max_c - min_c;

      // Sắc tố lá khỏe (xanh lục) hoặc lá bệnh (vàng, nâu đốm, sương mai)
      bool is_green_leaf  = (g > r + 6) && (g > b + 10) && (sat >= 18);
      bool is_yellow_leaf = (r > b + 18) && (g > b + 14) && (sat >= 22) && (r - g < 45);
      bool is_dark_spot   = (max_c < 95) && (g >= b);

      if (is_green_leaf || is_yellow_leaf || is_dark_spot) {
        leaf_px++;
      }
      total_px++;
    }
  }
  return (total_px > 0) ? ((float)leaf_px / total_px) : 0.0f;
}

// ================= 7. KHỞI TẠO CAMERA & TÁC VỤ AI =================
bool initCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.frame_size   = FRAMESIZE_240X240;
  config.pixel_format = PIXFORMAT_JPEG;
  config.grab_mode    = CAMERA_GRAB_LATEST;
  config.fb_location  = CAMERA_FB_IN_PSRAM;
  config.jpeg_quality = 16;
  config.fb_count     = 2;

  if (esp_camera_init(&config) != ESP_OK) return false;

  sensor_t * s = esp_camera_sensor_get();
  if (s->id.PID == OV3660_PID) {
    s->set_vflip(s, 1);
    s->set_brightness(s, 1);
    s->set_contrast(s, 1);
    s->set_saturation(s, 0);
    s->set_aec2(s, 1);
    s->set_awb_gain(s, 1);
  }
  return true;
}

bool initTFLite() {
  model = tflite::GetModel(g_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) return false;

  tensor_arena = (uint8_t*)ps_malloc(TENSOR_ARENA_SIZE);
  if (!tensor_arena) return false;

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, TENSOR_ARENA_SIZE, &micro_error_reporter);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) return false;

  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);
  return true;
}

void camCaptureTask(void *pvParameters) {
  unsigned long last_tick = millis();

  while (true) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
      vTaskDelay(5 / portTICK_PERIOD_MS);
      continue;
    }

    unsigned long now = millis();
    float inst_fps = 1000.0f / (now - last_tick + 1);
    last_tick = now;

    if (fb->len <= MAX_JPEG_SIZE && xSemaphoreTake(dataMutex, 10 / portTICK_PERIOD_MS) == pdTRUE) {
      memcpy(latest_jpeg_buf, fb->buf, fb->len);
      latest_jpeg_len = fb->len;
      frame_seq++;
      measured_cam_fps = (measured_cam_fps == 0.0f) ? inst_fps : (measured_cam_fps * 0.85f + inst_fps * 0.15f);

      if (!has_ai_frame) {
        memcpy(ai_jpeg_buf, fb->buf, fb->len);
        ai_jpeg_len = fb->len;
        has_ai_frame = true;
      }
      xSemaphoreGive(dataMutex);
    }

    esp_camera_fb_return(fb);
    vTaskDelay(5 / portTICK_PERIOD_MS);
  }
}

void aiInferTask(void *pvParameters) {
  float input_scale = input_tensor->params.scale;
  int input_zero_point = input_tensor->params.zero_point;
  float output_scale = output_tensor->params.scale;
  int output_zero_point = output_tensor->params.zero_point;
  float score_ema[NUM_CLASSES] = {0};

  while (true) {
    size_t work_len = 0;
    if (xSemaphoreTake(dataMutex, 10 / portTICK_PERIOD_MS) == pdTRUE) {
      if (has_ai_frame) {
        work_len = ai_jpeg_len;
        memcpy(ai_work_buf, ai_jpeg_buf, work_len);
        has_ai_frame = false;
      }
      xSemaphoreGive(dataMutex);
    }

    if (work_len > 0 && fmt2rgb888(ai_work_buf, work_len, PIXFORMAT_JPEG, rgb_buffer)) {
      float leaf_ratio = computeLeafPixelRatio(rgb_buffer, CAM_W, CAM_H);

      int8_t* input_data = input_tensor->data.int8;
      for (int y = 0; y < MODEL_INPUT_H; y++) {
        int src_y = (y * CAM_H) / MODEL_INPUT_H;
        for (int x = 0; x < MODEL_INPUT_W; x++) {
          int src_x = (x * CAM_W) / MODEL_INPUT_W;
          int src_idx = (src_y * CAM_W + src_x) * 3;
          int dst_idx = (y * MODEL_INPUT_W + x) * 3;

          input_data[dst_idx]     = (int8_t)((rgb_buffer[src_idx + 2] / input_scale) + input_zero_point);
          input_data[dst_idx + 1] = (int8_t)((rgb_buffer[src_idx + 1] / input_scale) + input_zero_point);
          input_data[dst_idx + 2] = (int8_t)((rgb_buffer[src_idx]     / input_scale) + input_zero_point);
        }
      }

      if (interpreter->Invoke() == kTfLiteOk) {
        int best_id = 0;
        float best_score = -1.0f;
        float second_score = -1.0f;

        for (int i = 0; i < NUM_CLASSES; i++) {
          float prob = (output_tensor->data.int8[i] - output_zero_point) * output_scale;
          score_ema[i] = score_ema[i] * 0.65f + prob * 0.35f;

          if (score_ema[i] > best_score) {
            second_score = best_score;
            best_score = score_ema[i];
            best_id = i;
          } else if (score_ema[i] > second_score) {
            second_score = score_ema[i];
          }
        }

        float margin = best_score - second_score;
        float conf_pct = best_score * 100.0f;
        int state_type = 0; // Mặc định: Không phải lá hoa hồng

        // Chỉ xác nhận là lá hoa hồng khi vùng trung tâm có đủ sắc tố lá (>=22%),
        // độ tin cậy AI >= 75% và vượt trội rõ rệt so với nhãn đứng thứ hai (>= 25%)
        if (leaf_ratio >= 0.22f && conf_pct >= 75.0f && margin >= 0.25f) {
          state_type = (best_id == 3) ? 1 : 2;
        } else {
          // Hiển thị mức độ không khớp hoặc độ tự tin thấp
          conf_pct = (leaf_ratio < 0.22f) ? (100.0f - leaf_ratio * 100.0f) : conf_pct;
        }

        if (xSemaphoreTake(dataMutex, 10 / portTICK_PERIOD_MS) == pdTRUE) {
          shared_state_type = state_type;
          shared_class_id   = best_id;
          shared_conf       = conf_pct;
          xSemaphoreGive(dataMutex);
        }
      }
    }
    vTaskDelay(25 / portTICK_PERIOD_MS);
  }
}

void setup() {
  Serial.begin(115200);
  delay(800);
  Serial.println("\n--- KHỞI ĐỘNG HỆ THỐNG AI HOA HỒNG (DUAL-PORT SERVER) ---");

  rgb_buffer      = (uint8_t*)ps_malloc(CAM_W * CAM_H * 3);
  latest_jpeg_buf = (uint8_t*)ps_malloc(MAX_JPEG_SIZE);
  ai_jpeg_buf     = (uint8_t*)ps_malloc(MAX_JPEG_SIZE);
  ai_work_buf     = (uint8_t*)ps_malloc(MAX_JPEG_SIZE);
  dataMutex       = xSemaphoreCreateMutex();

  if (!initCamera() || !initTFLite()) {
    Serial.println("Lỗi khởi tạo Camera hoặc TFLite!");
    while (true) delay(1000);
  }

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  WiFi.setSleep(false);
  Serial.print("Đang kết nối Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(300);
    Serial.print(".");
  }

  Serial.println("\n==========================================");
  Serial.print("Mở trình duyệt tại: http://");
  Serial.println(WiFi.localIP());
  Serial.println("==========================================");

  startWebServer();

  xTaskCreatePinnedToCore(camCaptureTask, "Cam_Task", 4096,  NULL, 3, NULL, 1);
  xTaskCreatePinnedToCore(aiInferTask,    "AI_Task",  16384, NULL, 1, NULL, 1);
}

void loop() {
  vTaskDelay(1000 / portTICK_PERIOD_MS);
}