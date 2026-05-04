#include <Phrase_recognition_inferencing.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include <driver/i2s.h>

#define I2S_WS 5
#define I2S_SD 6
#define I2S_SCK 4
#define I2S_PORT I2S_NUM_0

#define AUDIO_BUFFER_SIZE EI_CLASSIFIER_RAW_SAMPLE_COUNT
#define STRIDE_SIZE (EI_CLASSIFIER_RAW_SAMPLE_COUNT / 6)

int16_t audio_buffer[AUDIO_BUFFER_SIZE];
QueueHandle_t audio_queue;

const float hp_alpha = 0.96; 
float hp_prev_x = 0.0;
float hp_prev_y = 0.0;

const float agc_target_level = 15000.0; 
const float agc_max_gain = 15.0;        
const float agc_min_gain = 0.1;         
const float agc_attack = 0.01;          
const float agc_release = 0.0005;       
float current_gain = 1.0;
float signal_envelope = 0.0;

int16_t apply_high_pass_filter(int16_t input) {
  float x = (float)input;
  float y = hp_alpha * (hp_prev_y + x - hp_prev_x);
  hp_prev_x = x;
  hp_prev_y = y;
  return (int16_t)y;
}

int16_t apply_agc(int16_t input) {
  float x = abs((float)input);
  if (x > signal_envelope) {
    signal_envelope = signal_envelope + agc_attack * (x - signal_envelope);
  } else {
    signal_envelope = signal_envelope + agc_release * (x - signal_envelope);
  }
  if (signal_envelope < 1.0) signal_envelope = 1.0;
  
  float desired_gain = agc_target_level / signal_envelope;
  current_gain = current_gain + 0.05 * (desired_gain - current_gain);
  
  if (current_gain > agc_max_gain) current_gain = agc_max_gain;
  if (current_gain < agc_min_gain) current_gain = agc_min_gain;
  
  float output = (float)input * current_gain;
  if (output > 32767.0) output = 32767.0;
  if (output < -32768.0) output = -32768.0;
  return (int16_t)output;
}

int microphone_audio_signal_get_data(size_t offset, size_t length, float *out_ptr) {
    numpy::int16_to_float(&audio_buffer[offset], out_ptr, length);
    return 0;
}

void microphone_capture_task(void *pvParameters) {
  const int CHUNK_SIZE = 256;
  int32_t chunk_buffer[CHUNK_SIZE];

  while (1) {
    size_t bytes_read = 0;
    i2s_read(I2S_PORT, chunk_buffer, CHUNK_SIZE * sizeof(int32_t), &bytes_read, portMAX_DELAY);
    int samples_in_chunk = bytes_read / sizeof(int32_t);
    
    for (int i = 0; i < samples_in_chunk; i++) {
      int16_t raw_sample = (int16_t)(chunk_buffer[i] >> 16);
      raw_sample = apply_high_pass_filter(raw_sample);
      int16_t final_sample = apply_agc(raw_sample);
      xQueueSend(audio_queue, &final_sample, 0);
    }
  }
}

void setup() {
  Serial.begin(115200);
  while (!Serial);

  audio_queue = xQueueCreate(16000, sizeof(int16_t));

  i2s_config_t i2s_config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = 16000,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT, 
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT, 
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 16, 
    .dma_buf_len = 512,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };

  i2s_pin_config_t pin_config = {
    .bck_io_num = I2S_SCK,
    .ws_io_num = I2S_WS,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = I2S_SD
  };

  i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL);
  i2s_set_pin(I2S_PORT, &pin_config);

  xTaskCreatePinnedToCore(microphone_capture_task, "Mic_Task", 8192, NULL, 1, NULL, 0);

  for (int i = 0; i < AUDIO_BUFFER_SIZE; i++) {
    int16_t sample;
    xQueueReceive(audio_queue, &sample, portMAX_DELAY);
    audio_buffer[i] = sample;
  }
}

void loop() {
  memmove(audio_buffer, audio_buffer + STRIDE_SIZE, (AUDIO_BUFFER_SIZE - STRIDE_SIZE) * sizeof(int16_t));

  for (int i = 0; i < STRIDE_SIZE; i++) {
    int16_t sample;
    xQueueReceive(audio_queue, &sample, portMAX_DELAY);
    audio_buffer[(AUDIO_BUFFER_SIZE - STRIDE_SIZE) + i] = sample;
  }

  signal_t signal;
  signal.total_length = AUDIO_BUFFER_SIZE;
  signal.get_data = &microphone_audio_signal_get_data;

  ei_impulse_result_t result = { 0 };
  
  unsigned long start_time = millis();
  EI_IMPULSE_ERROR res = run_classifier(&signal, &result, false); 
  unsigned long end_time = millis();
  int manual_inference_time = end_time - start_time;

  if (res != EI_IMPULSE_OK) {
      return;
  }

  for (size_t ix = 0; ix < EI_CLASSIFIER_LABEL_COUNT; ix++) {
      Serial.printf("%s: %.0f\n", result.classification[ix].label, result.classification[ix].value * 100);
  }
  Serial.printf("timing: %d\n", manual_inference_time);
}