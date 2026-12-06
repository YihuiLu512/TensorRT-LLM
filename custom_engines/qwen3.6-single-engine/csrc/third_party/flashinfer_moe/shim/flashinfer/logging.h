#pragma once
// q36k shim for FlashInfer's spdlog-based logging.h: the vendored MoE routing code only emits one
// informational message (cooperative-launch SM split); it is dropped to avoid the spdlog dependency.
#define FLASHINFER_LOG_TRACE(...) ((void)0)
#define FLASHINFER_LOG_DEBUG(...) ((void)0)
#define FLASHINFER_LOG_INFO(...) ((void)0)
#define FLASHINFER_LOG_WARN(...) ((void)0)
#define FLASHINFER_LOG_ERROR(...) ((void)0)
#define FLASHINFER_LOG_CRITICAL(...) ((void)0)
