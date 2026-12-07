/*
 * Zero-config Promiscuous Wi-Fi CSI Receiver for ESP32-C6 (USB-Serial/JTAG).
 *
 * At boot:
 *  1. Scans 2.4 GHz channels to find the strongest local AP (home router).
 *  2. Locks onto that AP's primary/secondary channel in promiscuous mode.
 *  3. Streams raw CSI_DATA CSV rows over native USB-C (/dev/cu.usbmodem*)
 *     for every received OFDM frame (802.11a/g/n/ax).
 */

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "nvs_flash.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_netif.h"
#include "esp_wifi.h"

static const char *TAG = "c6_csi_rx";

static void wifi_csi_rx_cb(void *ctx, wifi_csi_info_t *info)
{
    if (!info || !info->buf || info->len <= 0) {
        return;
    }

    const wifi_pkt_rx_ctrl_t *rx_ctrl = &info->rx_ctrl;
    static uint32_t s_seq = 0;

    if (s_seq == 0) {
        printf("type,seq,mac,rssi,rate,noise_floor,fft_gain,agc_gain,channel,local_timestamp,sig_len,rx_format,len,first_word,data\n");
    }

    printf("CSI_DATA,%lu," MACSTR ",%d,%d,%d,0,0,%d,%lu,%d,%d,%d,%d,\"[%d",
           (unsigned long)s_seq,
           MAC2STR(info->mac),
           rx_ctrl->rssi,
           rx_ctrl->rate,
           rx_ctrl->noise_floor,
           rx_ctrl->channel,
           (unsigned long)rx_ctrl->timestamp,
           rx_ctrl->sig_len,
           rx_ctrl->cur_bb_format,
           info->len,
           info->first_word_invalid,
           info->buf[0]);

    for (int i = 1; i < info->len; i++) {
        printf(",%d", info->buf[i]);
    }
    printf("]\"\n");
    s_seq++;
}

static void wifi_sniffer_init(void)
{
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    ESP_ERROR_CHECK(esp_netif_init());
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));

    // Auto-detect the strongest local 2.4 GHz AP channel
    uint8_t best_ch = 6;
    wifi_second_chan_t best_sec = WIFI_SECOND_CHAN_NONE;
    int8_t best_rssi = -127;

    wifi_scan_config_t scan_cfg = {
        .show_hidden = true,
        .scan_type = WIFI_SCAN_TYPE_ACTIVE,
    };
    if (esp_wifi_scan_start(&scan_cfg, true) == ESP_OK) {
        uint16_t ap_num = 16;
        wifi_ap_record_t ap_records[16];
        if (esp_wifi_scan_get_ap_records(&ap_num, ap_records) == ESP_OK && ap_num > 0) {
            for (uint16_t i = 0; i < ap_num; i++) {
                if (ap_records[i].rssi > best_rssi) {
                    best_rssi = ap_records[i].rssi;
                    best_ch = ap_records[i].primary;
                    best_sec = ap_records[i].second;
                }
            }
            ESP_LOGI(TAG, "Locked onto strongest AP channel=%u sec=%d rssi=%d (found %u APs)",
                     best_ch, (int)best_sec, best_rssi, ap_num);
        }
    }

    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));
    ESP_ERROR_CHECK(esp_wifi_set_channel(best_ch, best_sec));

    wifi_csi_config_t csi_config = {
        .enable                 = true,
        .acquire_csi_legacy     = true,
        .acquire_csi_ht20       = true,
        .acquire_csi_ht40       = true,
        .acquire_csi_su         = true,
        .acquire_csi_mu         = true,
        .acquire_csi_dcm        = true,
        .acquire_csi_beamformed = true,
        .acquire_csi_he_stbc    = 2,
        .val_scale_cfg          = false,
        .dump_ack_en            = false,
        .reserved               = false,
    };
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(wifi_csi_rx_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
    ESP_LOGI(TAG, "Promiscuous Wi-Fi CSI capture active on ch %u", best_ch);
}

void app_main(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    wifi_sniffer_init();

    // Keep main task idle while CSI callback streams over USB-Serial/JTAG
    while (1) {
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}
