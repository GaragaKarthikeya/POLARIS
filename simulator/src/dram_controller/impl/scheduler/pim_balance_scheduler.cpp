#include <vector>

#include "base/base.h"
#include "dram_controller/pim_controller.h"
#include "dram_controller/pim_scheduler.h"

namespace Ramulator {

class PIMScheduler_Balance final : public IPIMScheduler, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IPIMScheduler, PIMScheduler_Balance, "PIMScheduler_Balance", "PIM Scheduler.")

  private:
    IPIMDRAM* m_dram;

    int m_clk = -1;

    bool m_is_debug; 
    int m_bank_num;
    int m_channel_id;
    double m_pim_water_mark = 0.8;
    int m_pim_req_ensure = 20;

    bool m_cpu_mode = true;
  public:
    void init() override {
      m_pim_water_mark = param<float>("pim_water_mark").desc("Threshold for ensuring pim req.").default_val(0.8f);
      m_pim_req_ensure = param<int>("pim_req_ensure").desc("Threshold for ensuring pim req.").default_val(10);
    }

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {
      m_dram = cast_parent<IPIMDRAMController>()->m_dram;
      m_channel_id = cast_parent<IPIMDRAMController>()->m_channel_id;
      int n_ra = m_dram->m_organization.count[m_dram->m_levels("rank")];
      int n_bg = m_dram->m_organization.count[m_dram->m_levels("bankgroup")];
      int n_ba = m_dram->m_organization.count[m_dram->m_levels("bank")];
      m_bank_num = n_ra * n_bg * n_ba;
    }

    ReqBuffer::iterator compare(ReqBuffer::iterator req1, ReqBuffer::iterator req2) override {
      bool is_cpu1 = req1->type_id < Request::Type::CPURequest;
      bool is_cpu2 = req2->type_id < Request::Type::CPURequest;
      bool ready1 = m_dram->check_ready(req1->command, req1->addr_vec);
      bool ready2 = m_dram->check_ready(req2->command, req2->addr_vec);


      //CPU-First if in cpu mode
      // if (m_cpu_mode) {
      if (false){
        if (is_cpu1 ^ is_cpu2){
          if (is_cpu1){
            return req1;
          } else {
            return req2;
          }
        }
      }

      //ready first
      if (ready1 ^ ready2) {
        if (ready1) {
          return req1;
        } else {
          return req2;
        }
      }

      // Fallback to FCFS
      if (req1->arrive <= req2->arrive) {
        return req1;
      } else {
        return req2;
      } 
    }

    ReqBuffer::iterator get_best_request(ReqBuffer& buffer) override {
      // check whether it is a cpu/pim mixed buffer
      int cpu_req_num = 0;
      int pim_req_num = 0;
      for (auto& req : buffer) {
        if (req.type_id < Request::Type::CPURequest) {
          cpu_req_num++;
        }
        if (req.type_id > Request::Type::CPURequest) {
          pim_req_num++;
        }
      }
      if (cpu_req_num > 0 && pim_req_num > 0) {
        // means it is mixed buffer!
        if (cpu_req_num > pim_req_num * (1 - m_pim_water_mark)) {
          // means it is cpu buffer!
          m_cpu_mode = true;
        }
        else {
          // means it is pim buffer!
          m_cpu_mode = false;
        }
      }
      else if (pim_req_num > 0) {
        m_cpu_mode = false;
      }
      else if (cpu_req_num > 0) {
        m_cpu_mode = true;
      }


      if (buffer.size() == 0) {
        return buffer.end();
      }

      for (auto& req : buffer) {
        req.command = m_dram->get_preq_command(req.final_command, req.addr_vec);
      }

      //auto candidate = buffer.begin();
      //for (auto next = std::next(buffer.begin(), 1); next != buffer.end(); next++) {
      //  if (m_dram->is_pim_mode(candidate->addr_vec)) {
      //    candidate = next;
      //    continue;
      //  }
      //  if (!m_dram->is_pim_mode(next->addr_vec)) {
      //    candidate = compare(candidate, next);
      //  }
      //}
      auto candidate = buffer.end();
      // find first non-blocked request
      for (int i = 0; i < buffer.size(); i++) {
        auto req_it = std::next(buffer.begin(), i);
        if (m_dram->is_pim_mode(req_it->addr_vec)) {
          if (m_channel_id == 0 && m_dram->vec2bankid(req_it->addr_vec) == 0) {
            //printf("\tfind bank %d is blocked\n", m_dram->vec2bankid(req_it->addr_vec));
          }
          auto bank_id = m_dram->vec2bankid(req_it->addr_vec);
          if (m_blocked_req_arrive_time[bank_id] == 0 || m_blocked_req_arrive_time[bank_id] > req_it->arrive && req_it->type_id < Request::Type::CPURequest) {
            m_blocked_req_arrive_time[bank_id] = req_it->arrive;
          }

            if (m_debug) {
              std::stringstream ss;
              for (auto &av: req_it->addr_vec){
                ss << av << " ";
              }
              printf("check %p %s, is in pim mode, skip\n", req_it, ss.str().c_str());
            }
          continue;
        }
        else{
          if (candidate == buffer.end()) {
            candidate = req_it;
            if (m_debug) {
              std::stringstream ss;
              for (auto &av: req_it->addr_vec){
                ss << av << " ";
              }
              printf("set candidate to %p, %s, is_cpu %d, is_ready %d\n", candidate, ss.str().c_str(), req_it->type_id < Request::Type::CPURequest, m_dram->check_ready(req_it->command, req_it->addr_vec));
            }
          }
          else {
            auto last_candidate = candidate;
            candidate = compare(candidate, req_it);
            if (m_debug) {
              std::stringstream ss_last;
              for (auto &av: req_it->addr_vec){
                ss_last << av << " ";
              }
              std::stringstream ss;
              for (auto &av: candidate->addr_vec){
                ss << av << " ";
              }
              printf("comparing with %p %s, is_cpu %d, is_ready %d, update candidate to %p %s, is_cpu %d, is_ready %d\n", req_it, ss_last.str().c_str(), req_it->type_id < Request::Type::CPURequest, m_dram->check_ready(req_it->command, req_it->addr_vec), candidate, ss.str().c_str(), candidate->type_id < Request::Type::CPURequest, m_dram->check_ready(candidate->command, candidate->addr_vec));
            }
          }
        }
      }

      return candidate;
    }

    virtual void tick() override {
      m_clk++;
      m_blocked_req_arrive_time = std::vector<Clk_t>(m_bank_num, 0);
      if (m_channel_id == 0) {
        //printf("[scheduler clk %d] Reset block time, size: %d\n", m_clk, m_blocked_req_arrive_time.size());
      }
    }
};

}       // namespace Ramulator
