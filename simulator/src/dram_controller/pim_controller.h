#ifndef RAMULATOR_CONTROLLER_PIMCONTROLLER_H
#define RAMULATOR_CONTROLLER_PIMCONTROLLER_H

#include <vector>
#include <deque>

#include <spdlog/spdlog.h>
#include <yaml-cpp/yaml.h>

#include "base/base.h"
#include "dram/pim_dram.h"
#include "dram_controller/pim_scheduler.h"
#include "dram_controller/controller.h"
#include "dram_controller/pim_plugin.h"
#include "dram_controller/refresh.h"
#include "dram_controller/queue_analizer.h"

namespace Ramulator {

class IPIMDRAMController : public IDRAMController {
  RAMULATOR_REGISTER_INTERFACE(IPIMDRAMController, "PIMController", "PIM Memory Controller Interface");

  public:
    IPIMDRAM* m_dram = nullptr;
    IQueueAnalizer* m_queue_analizer = nullptr;
    IPIMScheduler* m_scheduler = nullptr;
    bool m_is_write_mode = false;
    size_t m_priority_req_count = 0;
    size_t m_read_req_count = 0;
    size_t m_write_req_count = 0;
    size_t m_active_req_count = 0;
    size_t m_open_writes = 0;      // CPU writes whose row was opened for them and whose data has not been sent yet
    virtual void tick() = 0;

    template <class T>
    T* get_plugin() {
      for (auto plugin : m_plugins) {
        T* cast = dynamic_cast<T*>(plugin);
        if (cast) {
          return cast;
        }
      }
      return nullptr;
    }

    virtual void clear_stats(){}

  protected:
    std::vector<IPIMControllerPlugin*> m_plugins;
};

}       // namespace Ramulator

#endif  // RAMULATOR_CONTROLLER_LIVECONTROLLER_H