#ifndef RAMULATOR_CONTROLLER_PIM_SCHEDULER_H
#define RAMULATOR_CONTROLLER_PIM_SCHEDULER_H

#include <vector>

#include <spdlog/spdlog.h>
#include <yaml-cpp/yaml.h>

#include "base/base.h"
#include "dram_controller/scheduler.h"
namespace Ramulator {

class IPIMScheduler : public IScheduler {
  RAMULATOR_REGISTER_INTERFACE(IPIMScheduler, "PIMScheduler", "Memory Controller Request Scheduler for PIM");

  //information for pim plugins
  public:
    std::vector<Clk_t> m_blocked_req_arrive_time;
    bool m_debug = false;
  
  public:
    virtual void tick() = 0;
    virtual void update_state_info(const std::vector<std::vector<int>> &_info){}
    virtual void update_issued_request(ReqBuffer::iterator req) {};
    virtual void update_send(const Request& req) {};
    virtual ReqBuffer::iterator compare_act_and_rw(ReqBuffer::iterator req_act, ReqBuffer::iterator req_rw) {return req_act;}
};

}       // namespace Ramulator

#endif  // RAMULATOR_CONTROLLER_RAMULATOR_CONTROLLER_LIVESCHEDULER_H_H