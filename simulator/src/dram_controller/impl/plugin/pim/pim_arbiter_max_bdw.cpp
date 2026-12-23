#include <vector>
#include <unordered_map>
#include <limits>
#include <random>
#include <filesystem>
#include <fstream>

#include "dram_controller/pim_controller.h"
#include "dram_controller/pim_scheduler.h"
#include "dram_controller/pim_plugin.h"
#include "dram_controller/impl/plugin/pim/pim_task_manager_single_bank.h"

namespace Ramulator {

class PIMArbiter_MaxBDW final: public IPIMControllerPlugin, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IPIMControllerPlugin, PIMArbiter_MaxBDW, "PIMArbiter_MaxBDW", "Arbiter for PIM scheduling max bandwidth.")
  friend class PIMDRAMController;
  private:
    Clk_t m_clk = 0;
    IPIMDRAM* m_dram = nullptr;
    IPIMScheduler* m_scheduler = nullptr;
    ReqBuffer m_pim_buffer;               // PIM request buffer
    AddrVec_t m_org;
    std::string m_pim_task_file_name;
    std::ofstream m_pim_task_file;
    int m_bank_num;
    int m_rank_num;
    int m_rank_bank_num;
    Clk_t m_early_stop = 0;

    Clk_t m_debug_param = 0;


    // buffer status
    std::vector<int> m_read_req_count_in_queue;
    std::vector<int> m_write_req_count_in_queue;
    std::vector<int> m_act_req_count_in_queue;
    std::vector<std::vector<int>> m_pim_req_count_in_queue;
    
    std::vector<bool> m_bank_in_cpu_mode;
    std::vector<bool> m_have_sent_after_switch;

    //pim task status
    int m_pim_data_width = 64;


  public:
    void init() override {
      m_pim_task_file_name = param<std::string>("pim_task_file_name").desc("The name of the pim task file").default_val("pim_task.txt");
    };

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {
      m_scheduler = cast_parent<IPIMDRAMController>()->m_scheduler;
      m_dram = cast_parent<IPIMDRAMController>()->m_dram;
      m_ctrl = cast_parent<IPIMDRAMController>();
      int channel_id = cast_parent<IPIMDRAMController>()->m_channel_id;
      m_org.resize(0); 
      int n_ra = m_dram->m_organization.count[m_dram->m_levels("rank")];
      int n_bg = m_dram->m_organization.count[m_dram->m_levels("bankgroup")];
      int n_ba = m_dram->m_organization.count[m_dram->m_levels("bank")];
      int n_ro = m_dram->m_organization.count[m_dram->m_levels("row")];
      int n_co = m_dram->m_organization.count[m_dram->m_levels("column")];
      m_bank_num = n_ra * n_bg * n_ba;
      m_org.push_back(n_ra);
      m_org.push_back(n_bg);
      m_org.push_back(n_ba);
      m_org.push_back(n_ro);
      m_org.push_back(n_co);
      m_bank_num = m_org[0] * m_org[1] * m_org[2];
      m_rank_num = m_org[0];
      m_rank_bank_num = m_org[1] * m_org[2];
      m_pim_task_file.open(m_pim_task_file_name + "_" + std::to_string(channel_id) + ".txt");

      m_pim_data_width = m_dram->m_pim_bitwidth;
      m_read_req_count_in_queue.resize(m_bank_num, 0);
      m_write_req_count_in_queue.resize(m_bank_num, 0);
      m_act_req_count_in_queue.resize(m_bank_num, 0);
      m_bank_in_cpu_mode.resize(m_bank_num, true);
      m_have_sent_after_switch.resize(m_bank_num, false);
      m_pim_req_count_in_queue.push_back(std::vector<int>(m_bank_num, 0));
      m_pim_buffer.max_size = 512*3 + 32;

      m_state_info.resize(1, std::vector<int>(m_bank_num, 1));
    };

    void update_tick(bool& request_found, ReqBuffer::iterator& req_it, ReqBuffer*& req_buffer) override {
      m_clk ++;

      // update bank state according to req num
      if (! m_ctrl->m_priority_req_count > 0){
        for (int bank_idx = 0; bank_idx < m_bank_num; bank_idx++){
          bool no_cpu = false, no_pim = false;
          if (m_act_req_count_in_queue[bank_idx] <= 0 && m_read_req_count_in_queue[bank_idx] <= 0) no_cpu = true;
          if (m_pim_req_count_in_queue[0][bank_idx] <= 0) no_pim = true;


                  if (m_clk== 14085 && bank_idx == 3 && m_ctrl->m_channel_id == 0){printf("\ttlag %d %d,%d %d %d\n", no_cpu, no_pim, m_act_req_count_in_queue[bank_idx], m_read_req_count_in_queue[bank_idx] , m_pim_req_count_in_queue[0][bank_idx]);}
          
          if (m_bank_in_cpu_mode[bank_idx] && no_cpu && !no_pim){ 
            m_bank_in_cpu_mode[bank_idx] = false;
            m_state_info[0][bank_idx] = 0;
            m_have_sent_after_switch[bank_idx] = false;
            if (bank_idx == 0 && m_ctrl->m_channel_id == 0){
              printf("[%d] switch to pim mode because no cpu\n", m_clk);
            }
          }
          else if (!m_bank_in_cpu_mode[bank_idx] && no_pim){
              m_bank_in_cpu_mode[bank_idx] = true;
              m_state_info[0][bank_idx] = 1;
              m_have_sent_after_switch[bank_idx] = false;
              if (bank_idx == 0 && m_ctrl->m_channel_id == 0){
                printf("[%d] switch to cpu mode because no pim\n", m_clk);
              }
            }
        }
      }
        

      if (request_found){ // if it is a pause request, update the task manager
        if (req_it->command == m_dram->m_commands("PIMPS") || req_it->command == m_dram->m_commands("PIMPS_L")) {
          request_found = false;
          return;
        }
      }

      
      if (request_found) {
        int bank_idx = m_dram->vec2bankid(req_it->addr_vec);
        if (! m_ctrl->m_priority_req_count > 0 && m_bank_in_cpu_mode[bank_idx] == false) request_found = false;
        else{
          if (!m_have_sent_after_switch[bank_idx]){
            update_req_counter(true, req_it);
            m_have_sent_after_switch[bank_idx] = true;
            return;
          }
          if (req_it->command == m_dram->m_commands("PRE")  && m_pim_req_count_in_queue[0][bank_idx] >0){
            // switch to pim mode
            m_bank_in_cpu_mode[bank_idx] = false;
            m_state_info[0][bank_idx] = 0;
            request_found = false;
            m_have_sent_after_switch[bank_idx] = false;
            if (bank_idx == 0 && m_ctrl->m_channel_id == 0){
              printf("[%d] switch to pim mode when detect pre\n", m_clk);
            }
          }
          else{
            update_req_counter(true, req_it);
            return;
          }
        }
      }
    
      // if need refresh, do not send pim cmd
      if (m_ctrl->m_priority_req_count > 0)  return;

      // issue pim rwls/pim task
      if (!request_found){
        //means no bank is blocked
        std::vector<bool> bank_counter(m_bank_num, false);
        int all_bank_checked = 0;

    
        // strategy:
        // 
        // // send pim readwrite / loadstore / pimtask,
        if (m_pim_buffer.begin() -> type_id != Request::Type::PIMBarrier &&  all_bank_checked != m_bank_num) {
          int j = 0;
          for (auto req_it_temp = m_pim_buffer.begin(); j < m_pim_buffer.size(); j++, req_it_temp ++) {
            // auto req_it_temp = std::next(m_pim_buffer.begin(), j);
            if (req_it_temp -> type_id == Request::Type::PIMBarrier) break; // if touch a barrier, do not process following reqs.
            int bank_idx = m_dram->vec2bankid(req_it_temp->addr_vec);

            // only check the first one of a bank
            if (all_bank_checked == m_bank_num) break;
            if (bank_counter[bank_idx]) continue; 
            bank_counter[bank_idx] = true;
            all_bank_checked ++;

            if (m_dram->is_pim_mode(req_it_temp->addr_vec)) continue;
            if (m_bank_in_cpu_mode[bank_idx]) continue; // if in cpu mode, do not send

            if (req_it_temp->type_id == Request::Type::PIMTask) continue; // if the first req is a pim task, ignor it
            
            // otherwise, it is a PIMRW/PIMLS
            req_it_temp->command = m_dram->get_preq_command(req_it_temp->final_command, req_it_temp->addr_vec);
            if (! m_dram->check_ready(req_it_temp->command, req_it_temp->addr_vec)) continue;
            if (req_it_temp->command == m_dram->m_commands("PRE") || req_it_temp->command == m_dram->m_commands("PIMPRE")){
              if (m_have_sent_after_switch[bank_idx]){
                m_bank_in_cpu_mode[bank_idx] = true;
                m_state_info[0][bank_idx] = 1;
                m_have_sent_after_switch[bank_idx] = false;
                if (bank_idx == 0 && m_ctrl->m_channel_id == 0){
                  printf("[%d] switch to cpu mode when detect pre\n", m_clk);
                }
                continue;
              }
            }
            m_have_sent_after_switch[bank_idx] = true;
            req_it = req_it_temp;
            request_found = true;
            req_buffer = &m_pim_buffer;
            if (req_it_temp->command == req_it_temp->final_command) m_pim_req_count_in_queue[0][bank_idx] --;
            break;
          }
        }
        else if (m_pim_buffer.begin() -> type_id == Request::Type::PIMBarrier){
          m_pim_buffer.remove(m_pim_buffer.begin());
          m_pim_req_count_in_queue.erase(m_pim_req_count_in_queue.begin());
        }
      }

      // update bank status
      
    }

    void finalize() override {
  
    }

    bool update_send(const Request& req) override {
      if (req.type_id == Request::Type::Read || req.type_id == Request::Type::Write){
        int bank_idx = m_dram->vec2bankid(req.addr_vec);
        if (req.type_id == Request::Type::Read) {
          m_read_req_count_in_queue[bank_idx]++;
          return true;
        } else if (req.type_id == Request::Type::Write) {
          m_write_req_count_in_queue[bank_idx]++;
          return true;
        }
      }
      else if(is_barrier_req(req.type_id) || (req.type_id < Request::Type::RequestTypeLen && req.addr_vec[m_dram->m_levels("channel")] == m_ctrl->m_channel_id)){
        if (! is_supported_req(req.type_id)){
          throw std::runtime_error("[arbiter max bdw] req type id " + std::to_string(req.type_id) + " is not supported");
          exit(1);
        }
        bool res = m_pim_buffer.enqueue(req);
        if (res){
          if (!is_barrier_req(req.type_id)){
            int bank_idx = m_dram->vec2bankid(req.addr_vec);
            m_pim_req_count_in_queue[m_pim_req_count_in_queue.size() - 1][bank_idx] ++;
          }
          else{
            m_pim_req_count_in_queue.push_back(std::vector<int>(m_bank_num, 0));
            printf("\tflag dect barrier, add a seg %d\n", m_pim_req_count_in_queue.size());
          }
        }
        return res;
      }
      return false;
    }


    bool busy() override {
      // if (!(m_pim_buffer.size() > 0 || m_send_buffer.size() > 0 || m_paused_banks.size() > 0 || !m_pim_task_manager.isAllVoid())){
      //   printf("%d Finished! %d %d %d %d\n", m_clk, m_pim_buffer.size(), m_send_buffer.size(), m_paused_banks.size(), m_pim_task_manager.isAllVoid());
      // }
      return m_pim_buffer.size() > 0;
    }

    bool update_req_counter(bool send0_issue1, ReqBuffer::iterator req_it){
      if (send0_issue1 == true){//issue
        int bank_idx = m_dram->vec2bankid(req_it->addr_vec);
        if (req_it->type_id == Request::Type::Read || req_it->type_id == Request::Type::Write) {
          if (m_dram->m_command_meta(req_it->command).is_opening){
            m_act_req_count_in_queue[bank_idx] ++;
            if (bank_idx == 3 && m_ctrl->m_channel_id == 0){
              printf("[%d] act buffer ++ %d\n", m_clk, m_act_req_count_in_queue[bank_idx]);
            }
            if (req_it->type_id == Request::Type::Read) {
              m_read_req_count_in_queue[bank_idx]--;
            } else if (req_it->type_id == Request::Type::Write) {
              m_write_req_count_in_queue[bank_idx]--;
            }
          }
          else if (req_it->command == req_it->final_command){
            if (m_act_req_count_in_queue[bank_idx] > 0){
              m_act_req_count_in_queue[bank_idx] --;
            if (bank_idx == 3 && m_ctrl->m_channel_id == 0){
              printf("[%d] act buffer -- %d\n", m_clk, m_act_req_count_in_queue[bank_idx]);
            }
            }
            else{
              if (req_it->type_id == Request::Type::Read) {
                m_read_req_count_in_queue[bank_idx]--;
              } else if (req_it->type_id == Request::Type::Write) {
                m_write_req_count_in_queue[bank_idx]--;
              }
            }  
          }
        }
      }
      return true;
    }

    inline bool is_barrier_req(const int& req_id){
      return req_id == Request::Type::PIMBarrier;
    }
    inline bool is_supported_req(const int&req_id){
      return req_id == Request::Type::PIMLoad || req_id == Request::Type::PIMStore || req_id == Request::Type::PIMWrite || req_id == Request::Type::PIMRead || req_id == Request::Type::PIMBarrier;
    }
  };

}       // namespace Ramulator
