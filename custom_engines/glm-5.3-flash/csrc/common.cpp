#include "common.h"

#include <chrono>
#include <cstdarg>
#include <ctime>
#include <mutex>

namespace glm {

namespace {
LogLevel g_level = LogLevel::kInfo;
std::mutex g_log_mu;
}  // namespace

LogLevel log_level() { return g_level; }
void set_log_level(LogLevel l) { g_level = l; }

void log_msg(LogLevel l, const char* fmt, ...) {
  if (static_cast<int>(l) > static_cast<int>(g_level)) return;
  static const char* names[] = {"ERROR", "WARNING", "INFO", "DEBUG"};
  char buf[4096];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  std::time_t t = std::time(nullptr);
  char ts[32];
  std::strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", std::localtime(&t));
  std::lock_guard<std::mutex> lk(g_log_mu);
  fprintf(stderr, "[%s] [glm5] [%s] %s\n", ts, names[static_cast<int>(l)], buf);
  fflush(stderr);
}

double now_sec() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

}  // namespace glm
