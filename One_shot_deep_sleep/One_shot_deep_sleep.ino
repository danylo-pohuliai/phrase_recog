#include <Phrase_recognition_inferencing.h>
#include <driver/i2s.h>
#include "esp_sleep.h"
#include "esp_system.h"

#define I2S_SCK 4
#define I2S_WS  5
#define I2S_SD  6
#define PIN_SYNC_WAKE       11 
#define PIN_SYNC_DMA        12 
#define PIN_SYNC_INFERENCE  10 
#define S3_TX_PIN 13
#define S3_RX_PIN 14
#define WAKE_BUTTON_PIN GPIO_NUM_0 
#define I2S_PORT I2S_NUM_0
#define SAMPLE_RATE 16000
#define FRAME_SIZE 1024

short audio_buffer[EI_CLASSIFIER_RAW_SAMPLE_COUNT];

void setup() {
    pinMode(PIN_SYNC_WAKE, OUTPUT);
    pinMode(PIN_SYNC_DMA, OUTPUT);
    pinMode(PIN_SYNC_INFERENCE, OUTPUT);
    
    digitalWrite(PIN_SYNC_DMA, LOW);
    digitalWrite(PIN_SYNC_INFERENCE, LOW);
    digitalWrite(PIN_SYNC_WAKE, HIGH); 

    Serial.begin(115200);

    esp_sleep_wakeup_cause_t wakeup_reason = esp_sleep_get_wakeup_cause();
    if (wakeup_reason != ESP_SLEEP_WAKEUP_EXT0) {
        go_to_deep_sleep();
    }

    i2s_config_t i2s_config = {
        .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
        .sample_rate = SAMPLE_RATE,
        .bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT,
        .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
        .communication_format = I2S_COMM_FORMAT_STAND_I2S,
        .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
        .dma_buf_count = 4,
        .dma_buf_len = FRAME_SIZE,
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
    i2s_start(I2S_PORT);
    delay(10);
    digitalWrite(PIN_SYNC_WAKE, LOW); 
    digitalWrite(PIN_SYNC_DMA, HIGH);
    
    size_t bytes_read;
    i2s_read(I2S_PORT, (void*)audio_buffer, sizeof(audio_buffer), &bytes_read, portMAX_DELAY);    
    digitalWrite(PIN_SYNC_DMA, LOW); 

    signal_t signal;
    signal.total_length = EI_CLASSIFIER_RAW_SAMPLE_COUNT;
    signal.get_data = &microphone_audio_signal_get_data; 
    
    ei_impulse_result_t result = { 0 };
    uint32_t free_heap_before = esp_get_free_heap_size();
    digitalWrite(PIN_SYNC_INFERENCE, HIGH);
    
    EI_IMPULSE_ERROR res = run_classifier(&signal, &result, false);
    
    digitalWrite(PIN_SYNC_INFERENCE, LOW);
    i2s_driver_uninstall(I2S_PORT);

    uint32_t min_free_heap = esp_get_minimum_free_heap_size();
    uint32_t peak_ram_used = free_heap_before - min_free_heap;
    
    UBaseType_t stack_watermark = uxTaskGetStackHighWaterMark(NULL);

    float best_confidence = 0.0;
    const char* best_label = "unknown";
    if (res == EI_IMPULSE_OK) {
        for (size_t ix = 0; ix < EI_CLASSIFIER_LABEL_COUNT; ix++) {
            if (result.classification[ix].value > best_confidence) {
                best_confidence = result.classification[ix].value;
                best_label = result.classification[ix].label;
            }
        }
    }

	Serial1.begin(115200, SERIAL_8N1, S3_RX_PIN, S3_TX_PIN);
    
    Serial1.printf(
        "Model: %s\n"
        "DSP: %d ms\n"
        "NN: %d ms\n"
        "PeakRAM: %u B\n"
        "Arena: %d B\n"
        "Stack: %u\n"
        "Res: %s (%.2f)\n"
        "EOF\n",
        EI_CLASSIFIER_PROJECT_NAME,
        result.timing.dsp,
        result.timing.classification,
        peak_ram_used,
        EI_CLASSIFIER_TFLITE_LARGEST_ARENA_SIZE,
        (uint32_t)stack_watermark,
        best_label,
        best_confidence
    );

    Serial1.flush();
    go_to_deep_sleep();
}

void loop() { }

void go_to_deep_sleep() {
    Serial.flush(); 
    esp_sleep_enable_ext0_wakeup(WAKE_BUTTON_PIN, 0); 
    esp_deep_sleep_start(); 
}

int microphone_audio_signal_get_data(size_t offset, size_t length, float *out_ptr) {
    numpy::int16_to_float(&audio_buffer[offset], out_ptr, length);
    return 0;
}