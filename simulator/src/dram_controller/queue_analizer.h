#ifndef     RAMULATOR_CONTROLLER_QUEUEANALIZER_H
#define     RAMULATOR_CONTROLLER_QUEUEANALIZER_H

#include <vector>
#include <string>

#include "base/base.h"
#include "dram/pim_dram.h"

namespace Ramulator {

class IQueueAnalizer {
  RAMULATOR_REGISTER_INTERFACE(IQueueAnalizer, "QueueAnalizer", "Queue Analizer Interface.");
  protected:
    IDRAMController* m_ctrl = nullptr;
    IPIMDRAM* m_dram = nullptr;

  public:
    virtual bool update_send(const Request& req) = 0;
    virtual bool update_issue(const Request& req, Clk_t m_clk) = 0;
    virtual bool can_send_pre(const Request& req) {return true;}
    virtual Clk_t predict(const int bank_idx, const int command, Clk_t m_clk) = 0;
    virtual Clk_t predict(const Request& req, Clk_t m_clk){return predict(m_dram->vec2bankid(req.addr_vec), req.command, m_clk);};
    virtual int predict_bus(const Request& req, Clk_t m_clk) = 0;

    virtual void debug_print(int inp1, int inp2, int inp3){}

    // Live runs: change the thresholds at run time
    virtual void set_knobs(int pred_th, int bus_th, Clk_t io_send_interval){}

};

}        // namespace Ramulator


#endif   // RAMULATOR_CONTROLLER_QUEUEANALIZER_H