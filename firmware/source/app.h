#pragma once
#include <stdint.h>
#include "plat.h"

#define APP_NAME "KRUPP NEURAL"
#define APP_SPLASH
void app_splash(void);
#define APP_BLOCK 256u
#define APP_TOUCH
#define APP_OVERLOAD
#define APP_DIAGNOSTIC_SNAPSHOT
enum { OBJ_SETTINGS, OBJ_PANEL, OBJ_BLE, OBJ_NOBJ };
#define APP_STORE_MAP {0xFC000u, 0xDC000u, 0xDE000u}
void app_init(void);
void app_panic(void);
void app_render(int32_t *lr, uint32_t n, uint32_t master_q12);
void app_overload(void);
void app_ui_init(void);
void app_frame(void);
void app_input_only(void);
void app_say(const char *a, const char *b);
uint32_t app_diagnostic_snapshot(uint32_t *values, uint32_t capacity);
