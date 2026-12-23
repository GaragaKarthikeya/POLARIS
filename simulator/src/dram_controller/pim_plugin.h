#ifndef     RAMULATOR_CONTROLLER_PIM_PLUGIN_H
#define     RAMULATOR_CONTROLLER_PIM_PLUGIN_H

#include <vector>
#include <string>

#include "base/base.h"
#include "dram_controller/plugin.h"


namespace Ramulator {

class IPIMDRAMController;

class IPIMControllerPlugin: public IControllerPlugin {
  RAMULATOR_REGISTER_INTERFACE(IPIMControllerPlugin, "PIMControllerPlugin", "Plugins for the PIM memory controller.");
  friend class IPIMDRAMController;
  protected:
    IPIMDRAMController* m_ctrl = nullptr;
  public:
    std::vector<std::vector<int>> m_state_info;

  public:
    virtual bool update_send(const Request& req) = 0;
    virtual void update_tick(bool& request_found, ReqBuffer::iterator& req_it, ReqBuffer*& req_buffer) = 0;
    virtual void update(bool request_found, ReqBuffer::iterator& req_it){}
    virtual bool busy() { return false; }
};

}        // namespace Ramulator


#endif   // RAMULATOR_CONTROLLER_PLUGIN_H