#include <vector>

#include "base/base.h"
#include "dram_controller/pim_controller.h"
#include "dram_controller/pim_scheduler.h"

namespace Ramulator {

class PIMScheduler_Cluster : public IPIMScheduler, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IPIMScheduler, PIMScheduler_Cluster, "PIMScheduler_Cluster", "PIM Scheduler.")

  private:
    IPIMDRAM* m_dram;
    IQueueAnalizer* m_analizer = nullptr;


    int m_clk = -1;

    bool m_is_debug; 
    int m_bank_num;
    int m_rank_bank_num;
    int m_channel_id;
    int m_rank_num;
    int m_debug_clk = 0;

  public:
    void init() override {
    }

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {
      m_dram = cast_parent<IPIMDRAMController>()->m_dram;
      m_channel_id = cast_parent<IPIMDRAMController>()->m_channel_id;


      m_analizer = cast_parent<IPIMDRAMController>()->m_queue_analizer;
    }

    ReqBuffer::iterator compare(ReqBuffer::iterator req1, ReqBuffer::iterator req2) override {
      bool ready1 = m_dram->check_ready(req1->command, req1->addr_vec);
      bool ready2 = m_dram->check_ready(req2->command, req2->addr_vec);

      bool same_bank = true;
      for (int i = 0; i <= m_dram->m_levels("bank"); i++){
        if (req1->addr_vec[i] != req2->addr_vec[i]) same_bank = false;
      }
      if (same_bank){
        bool row_hit1 = m_dram->check_rowbuffer_hit(req1->command, req1->addr_vec);
        bool row_hit2 = m_dram->check_rowbuffer_hit(req2->command, req2->addr_vec);

        if (row_hit1 ^ row_hit2) {
          if (row_hit1) {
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
      if (buffer.size() == 0) {
        return buffer.end();
      }

      for (auto& req : buffer) {
        req.command = m_dram->get_preq_command(req.final_command, req.addr_vec);
        
      }

      // find first non-blocked request
      auto candidate = buffer.begin();
      int counter = 0;
      for (auto next = std::next(buffer.begin(), 1); next != buffer.end(); next++) {
        // if (counter + cast_parent<IPIMDRAMController>()->m_active_req_count > 5 && next->type_id < Request::Type::CPURequest){
        //   if (next->command == m_dram->m_commands("PRE") || next->command == m_dram->m_commands("PIMPS") || next->command == m_dram->m_commands("PIMPS_L") ||next->command == m_dram->m_commands("ACT-1")){
        //     continue;
        //   }
        // }
        // if (counter + cast_parent<IPIMDRAMController>()->m_active_req_count > 3 && next->type_id < Request::Type::CPURequest){
        //   if (next->command == m_dram->m_commands("ACT-1")){
        //     continue;
        //   }
        // }
        int tobeissue = -1;
        if (next->type_id  == Request::Type::Read){
          // if (next->command == m_dram->m_commands("PRE")){
          //   if (!m_analizer->can_send_pre(*next)) continue;
          // }
          tobeissue = m_analizer->predict(*next, m_clk);
          // if (tobeissue > 0 && m_channel_id == 0 && m_dram->vec2bankid(next->addr_vec) == 0) printf("[FLAG] skip because pred!\n"); 
          if (tobeissue > 0) continue;
        }
        candidate = compare(candidate, next);
        counter++;
      }
        // if (candidate->type_id  == Request::Type::Read){
        //   // if (next->command == m_dram->m_commands("PRE")){
        //   //   if (!m_analizer->can_send_pre(*next)) continue;
        //   // }
        //   int tobeissue = m_analizer->predict(*candidate, m_clk);
        //   if (tobeissue > 0 && m_channel_id == 0 && m_dram->vec2bankid(candidate->addr_vec) == 0) printf("[FLAG] skip because pred! %d %d %d\n", tobeissue, m_clk, tobeissue + m_clk); 
        //   // if (tobeissue > 0) continue;
        // }
      return candidate;
    }

     ReqBuffer::iterator compare_act_and_rw(ReqBuffer::iterator req_act, ReqBuffer::iterator req_rw) override {
      if (req_act->command == req_act->final_command && req_rw->command == req_rw->final_command){
        return req_rw;
      }
      return req_act;
    }

    virtual void tick() override {
      m_clk++;
    }

  };

}       // namespace Ramulator
