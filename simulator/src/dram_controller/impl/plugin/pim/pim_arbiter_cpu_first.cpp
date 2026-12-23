#include <vector>
#include <unordered_map>
#include <limits>
#include <random>
#include <filesystem>
#include <fstream>

#include "dram_controller/pim_controller.h"
#include "dram_controller/pim_scheduler.h"
#include "dram_controller/pim_plugin.h"
#include "dram_controller/impl/plugin/pim/pim_task_manager.h"

namespace Ramulator {

class PIMArbiter_CPUFirst final: public IPIMControllerPlugin, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IPIMControllerPlugin, PIMArbiter_CPUFirst, "PIMArbiter_CPUFirst", "Arbiter for PIM scheduling.")
  friend class PIMDRAMController;
  private:
    Clk_t m_clk = 0;
    IPIMDRAM* m_dram = nullptr;
    IPIMScheduler* m_scheduler = nullptr;
    ReqBuffer m_pim_buffer;               // PIM request buffer
    ReqBuffer m_send_buffer;
    ReqBuffer m_active_buffer;
    AddrVec_t m_org;
    std::string m_pim_task_file_name;
    std::ofstream m_pim_task_file;
    Clk_t m_polling_interval = 50;
    Clk_t s_polling_counter = 0;
    Clk_t m_idle_threshold = 50;
    int s_polling_rank_idx = 0;
    int m_bank_num;
    int m_rank_num;
    Clk_t m_early_stop = 0;

    Clk_t m_debug_param = 0;

    // pim command id
    int m_pim_pause_req_id = -1;
    int m_pim_launch_req_id = -1;
    int m_polling_req_id = -1;

    // buffer status
    std::vector<int> m_read_req_count_in_queue;
    std::vector<int> m_write_req_count_in_queue;
    std::vector<int> m_activate_req_count_in_queue;

    //pim task status
    PIMTaskManager m_pim_task_manager;
    int m_pim_data_width = 64;
    std::vector<Clk_t> m_bank_idle_since;

    int s_block_pause_count = 0;

  public:
    void init() override {
      m_pim_task_file_name = param<std::string>("pim_task_file_name").desc("The name of the pim task file").default_val("pim_task.txt");
      //m_pim_data_width = param<int>("pim_data_width").desc("The width of the pim data").default_val(64);
      m_polling_interval = param<Clk_t>("polling_interval").desc("The interval of polling").default_val(50);
      m_idle_threshold = param<Clk_t>("idle_threshold").desc("The threshold of idle time").default_val(50);
      m_early_stop = param<Clk_t>("early_stop").desc("Early stop.").default_val(0);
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
      m_pim_task_file.open(m_pim_task_file_name + "_" + std::to_string(channel_id) + ".txt");

      m_pim_data_width = m_dram->m_pim_bitwidth;
      m_pim_task_manager.setup(m_bank_num, m_dram->m_timing_vals("nRPpb") + m_dram->m_timing_vals("nRCD") , m_pim_data_width, n_co);
      m_pim_task_manager.m_channel_id = channel_id;
      m_pim_task_manager.Reset();
      m_read_req_count_in_queue.resize(m_bank_num, 0);
      m_write_req_count_in_queue.resize(m_bank_num, 0);
      m_activate_req_count_in_queue.resize(m_bank_num, 0);
      m_bank_idle_since.resize(m_bank_num, 0);
      m_pim_buffer.max_size = 512*3 + 32;

      //update reqid
      m_pim_pause_req_id = m_dram->m_requests("pim-pause");
      m_pim_launch_req_id = m_dram->m_requests("pim-launch");
      m_polling_req_id = m_dram->m_requests("pim-polling");

      register_stat(s_block_pause_count).name("block_pause_count_" + std::to_string(channel_id));
    };

    void update_tick(bool& request_found, ReqBuffer::iterator& req_it, ReqBuffer*& req_buffer) override {
      m_clk ++;
      s_polling_counter ++;

      if (! request_found && m_send_buffer.size() > 0){
        request_found = true;
        req_it = m_send_buffer.begin();
        req_buffer = &m_send_buffer;
        return;
      }

      bool need_pause = false;
      //if (!request_found){
      std::vector<int> arg_sorted_req_arrive_time;
      arg_sorted_req_arrive_time.resize(m_scheduler->m_blocked_req_arrive_time.size());
      std::iota(arg_sorted_req_arrive_time.begin(), arg_sorted_req_arrive_time.end(), 0);
      std::sort(arg_sorted_req_arrive_time.begin(), arg_sorted_req_arrive_time.end(),
                [&](int left, int right) {
                    return m_scheduler->m_blocked_req_arrive_time[left] < m_scheduler->m_blocked_req_arrive_time[right];
                });
      for (int i = 0; i < arg_sorted_req_arrive_time.size(); i++) {
        int bank_idx = arg_sorted_req_arrive_time[i];
        int block_time = m_scheduler->m_blocked_req_arrive_time[bank_idx];
        if (block_time == 0) {
          continue;
        }
        if (request_found && block_time > req_it->arrive) {
          continue;
        }
        // send pim pause request
        int ra, bg, ba;
        std::tie(ra, bg, ba) = bank2vec(bank_idx);
        AddrVec_t pause_addr_vec = {m_ctrl->m_channel_id, ra, bg, ba, 0, 0};
        Request pause_req(pause_addr_vec, m_pim_pause_req_id);
        pause_req.final_command = m_dram->m_request_translations(pause_req.type_id);
        pause_req.command = pause_req.final_command;
        if (!m_dram->check_ready(pause_req.command, pause_req.addr_vec)) {
          continue;
        }
        //m_ctrl->priority_send(pause_req);
        m_send_buffer.enqueue(pause_req);
        if (m_ctrl->m_channel_id == 0) {
        //if (m_ctrl->m_channel_id == 0) {
          //printf("\tbank %d is the earliest blocked bank, send pim pause request to bank test!\n", bank_idx);
        }
        req_it = m_send_buffer.begin();
        request_found = true;
        req_buffer = &m_send_buffer;
        s_block_pause_count ++;
        need_pause = true;

        // update task_manager states
        m_pim_task_manager.TaskPause(bank_idx, m_clk);
        if (m_ctrl->m_channel_id == 0 && bank_idx == 8) {
          m_debug_param = m_clk;
        }
        break;
      }


      //}

      //printf("[pimcounters] clk: %d, request_found: %d\n", m_clk, request_found);
      if (request_found) {
        if (!need_pause) {// process the regular request
          //int bank_idx = vec2bank(req_it->addr_vec[0], req_it->addr_vec[1], req_it->addr_vec[2]);
          int bank_idx = m_dram->vec2bankid(req_it->addr_vec);
          if (req_it->type_id == Request::Type::Read || req_it->type_id == Request::Type::Write) {
            if (req_it->command == m_dram->m_commands("ACT-1")){
              if (req_it->type_id == Request::Type::Read) {
                m_read_req_count_in_queue[bank_idx]--;
                if (m_ctrl->m_channel_id == 0 && bank_idx == 0) {
                  // printf("[%d] arbiter Update Read request count in queue: %d\n", m_clk, m_read_req_count_in_queue[bank_idx]);
                }
              } else if (req_it->type_id == Request::Type::Write) {
                m_write_req_count_in_queue[bank_idx]--;
                if (m_ctrl->m_channel_id == 0 && bank_idx == 0) {
                  // printf("[%d] arbiter Update Write request count in queue: %d\n", m_clk, m_write_req_count_in_queue[bank_idx]);
                }
              }
              //m_active_buffer.enqueue(*req_it);
              m_activate_req_count_in_queue[bank_idx]++;
            }
            if (req_it->command == req_it->final_command) {
              // if (req_it->type_id == Request::Type::Read) {
              //   m_read_req_count_in_queue[bank_idx]--;
              // } else if (req_it->type_id == Request::Type::Write) {
              //   m_write_req_count_in_queue[bank_idx]--;
              // }
              //for (int i = 0; i < m_active_buffer.size(); i++) {
              //  auto req_it_temp = std::next(m_active_buffer.begin(), i);
              //  if (std::equal(req_it_temp->addr_vec.begin(), req_it_temp->addr_vec.end(), req_it->addr_vec.begin()) && req_it_temp->type_id == req_it->type_id) {
              //    m_active_buffer.remove(req_it_temp);
              //    m_activate_req_count_in_queue[bank_idx]--;
              //    break;
              //  }
              //}
              if (m_activate_req_count_in_queue[bank_idx] > 0) {
                m_activate_req_count_in_queue[bank_idx]--;
              }
              else{
                if (req_it->type_id == Request::Type::Read) {
                  m_read_req_count_in_queue[bank_idx]--;
                } else if (req_it->type_id == Request::Type::Write) {
                  m_write_req_count_in_queue[bank_idx]--;
                }
              }
              //printf("bank %d activate req count: %d\n", bank_idx, m_activate_req_count_in_queue[bank_idx]);
              //if (m_read_req_count_in_queue[bank_idx] == 0 && m_write_req_count_in_queue[bank_idx] == 0 && m_activate_req_count_in_queue[bank_idx] == 0) {
              if (m_activate_req_count_in_queue[bank_idx] == 0 && ((m_ctrl->m_is_write_mode && m_write_req_count_in_queue[bank_idx] == 0)||(! m_ctrl->m_is_write_mode && m_read_req_count_in_queue[bank_idx] == 0))) {
                m_bank_idle_since[bank_idx] = m_clk;
              }
            }
          }
        }
      }
      else{
        // if need refresh, do not send pim cmd
        if (m_ctrl->m_priority_req_count > 0) {
          return;
        }
        // issue pim rwls/pim task
        if (!request_found){
          //means no bank is blocked
          if (m_send_buffer.size() > 0) {
            for (int i = 0; i < m_send_buffer.size(); i++) {
              auto req_it_temp = std::next(m_send_buffer.begin(), i);
              req_it_temp->command = m_dram->get_preq_command(req_it_temp->final_command, req_it_temp->addr_vec);
              if (m_dram->check_ready(req_it_temp->command, req_it_temp->addr_vec)) {
                request_found = true;
                req_buffer = &m_send_buffer;
                return;
              }
            }
          }

          // send pim readwrite / loadstore, only when one bank's queue is empty
          if (m_pim_buffer.begin() -> type_id != Request::Type::PIMTask && m_pim_buffer.begin() -> type_id != Request::Type::PIMBarrier) {
            std::vector<bool> bank_counter(m_bank_num, false);
            for (int j = 0; j < m_pim_buffer.size(); j++) {
              auto req_it_temp = std::next(m_pim_buffer.begin(), j);
              if (req_it_temp->type_id == Request::Type::PIMTask || req_it_temp->type_id == Request::Type::PIMBarrier) {
                break;
              }
              if (bank_counter[m_dram->vec2bankid(req_it_temp->addr_vec)]) {
                // only send the first one of a bank
                continue;
              }
              bank_counter[m_dram->vec2bankid(req_it_temp->addr_vec)] = true;
              req_it_temp->command = m_dram->get_preq_command(req_it_temp->final_command, req_it_temp->addr_vec);
              if (m_dram->is_pim_mode(req_it_temp->addr_vec)) {
                continue;
              }
              for (int is = 0; is < m_send_buffer.size(); is++) {
                // if send buffer has the same bank, do not send
                auto req_it_temp_send = std::next(m_send_buffer.begin(), is);
                if (m_dram->vec2bankid(req_it_temp_send->addr_vec) == m_dram->vec2bankid(req_it_temp->addr_vec)) {
                  continue;
                }
              }
              if (! m_dram->check_ready(req_it_temp->command, req_it_temp->addr_vec)) {
                continue;
              }
              if (m_read_req_count_in_queue[m_dram->vec2bankid(req_it_temp->addr_vec)] > 0 || m_activate_req_count_in_queue[m_dram->vec2bankid(req_it_temp->addr_vec)] > 0) {
                continue;
              }
              if ((req_it_temp->type_id == Request::Type::PIMRead || req_it_temp->type_id == Request::Type::PIMWrite || req_it_temp-> type_id == Request::Type::PIMLoad || req_it_temp-> type_id == Request::Type::PIMStore) && m_clk - m_bank_idle_since[m_dram->vec2bankid(req_it_temp->addr_vec)] < m_idle_threshold) {
              continue;
              }
              // if act buffer is not empty, do not send pim read write! because pim read write will block other ranks read write
              //pre/act is allowed
              if (req_it_temp->type_id == Request::Type::PIMRead || req_it_temp->type_id == Request::Type::PIMWrite){
                int m_act_not_empty = false;
                for (int i = 0; i < m_activate_req_count_in_queue.size(); i++) {
                  if (m_activate_req_count_in_queue[i] > 0) {
                    m_act_not_empty = true;
                    break;
                  }
                }
                if (m_act_not_empty && req_it_temp->final_command == req_it_temp->command) {
                  continue;
                }
              }
              // if there is a read / act in the same rank, do not send pim write!
              if (!m_ctrl->m_is_write_mode) {
                int bank_num_per_rank = m_bank_num / m_rank_num;
                int rank_idx = req_it_temp->addr_vec[m_dram->m_levels("rank")];
                bool is_read_in_same_rank = false;
                for (int i = rank_idx * bank_num_per_rank; i < (rank_idx + 1) * bank_num_per_rank; i++) {
                  if (m_read_req_count_in_queue[i] > 0 || m_activate_req_count_in_queue[i] > 0) {
                    is_read_in_same_rank = true;
                    break;
                  }
                }
                if (req_it_temp->type_id == Request::Type::PIMWrite && is_read_in_same_rank) {
                  continue;
                }
              }
              
              //if there is a request ready in nBL time, do not send!
              //if (req_it_temp->type_id == Request::Type::PIMRead || req_it_temp->type_id == Request::Type::PIMWrite){
              //  `
              //}

              req_it = req_it_temp;
              request_found = true;
              req_buffer = &m_pim_buffer;
              //if (m_ctrl->m_channel_id == 0 && m_dram->vec2bankid(req_it->addr_vec) == 0) {
              if (m_ctrl->m_channel_id == 0 && req_it->addr_vec[1] == 1) {
                //printf("\tsend pim readwrite request at %d, pointer 0x%x, buffer_pointer 0x%p, %d\n", j, req_it, req_buffer, request_found);
                //std::cout.flush();
              }
              break;
            }
          }
          else if (m_pim_buffer.begin() -> type_id == Request::Type::PIMTask){
            // send pim task
            if (m_pim_task_manager.isVoid()){
              // means that this is a new pim task
              m_pim_task_manager.NewTask(m_pim_buffer.begin()->addr);
              if (m_ctrl->m_channel_id == 0) {
                printf("[%d] Set PIM Task\n", m_clk);
              }
            }
            //start to send
            for (int i = 0; i < m_bank_num; i++) {
              //if (m_bank_idle_since[i] == 0 || m_clk - m_bank_idle_since[i] < m_idle_threshold) {
              if (m_clk - m_bank_idle_since[i] < m_idle_threshold) {
                continue;
              }
              int ra, bg, ba;
              std::tie(ra, bg, ba) = bank2vec(i);
              AddrVec_t pim_launch_addr_vec = {m_ctrl->m_channel_id, ra, bg, ba, 0, 0};
              Request pim_launch_req(pim_launch_addr_vec, m_pim_launch_req_id);
              pim_launch_req.final_command = m_dram->m_request_translations(pim_launch_req.type_id);
              pim_launch_req.command = pim_launch_req.final_command;
              //if (m_read_req_count_in_queue[i] != 0 || m_write_req_count_in_queue[i] != 0 || m_activate_req_count_in_queue[i] != 0){
              if (m_activate_req_count_in_queue[i] != 0 || ((m_ctrl->m_is_write_mode && m_write_req_count_in_queue[i] != 0)||(! m_ctrl->m_is_write_mode && m_read_req_count_in_queue[i] != 0))) {
                // if (m_ctrl->m_channel_id == 0 && i == 8) {
                //   if (m_clk - m_debug_param > 1000 && m_pim_task_manager.m_task_start_cycle[i] == -1) {
                //     printf("\t\t[%d] Failed to send pim launch request to bank %d! read/write/activate req count is not 0\n", m_clk, i);
                //   }
                // }
                continue;
              }
              if (m_dram->is_pim_mode(pim_launch_addr_vec)) {
                continue;
              }
              if (! m_dram->check_ready(pim_launch_req.command, pim_launch_req.addr_vec)) {
                // if (m_ctrl->m_channel_id == 0 && i == 8) {
                //   if (m_clk - m_debug_param > 1000 && m_pim_task_manager.m_task_start_cycle[i] == -1) {
                //     printf("\t\t[%d] Failed to send pim launch request to bank %d! is not ready\n", m_clk, i);
                //   }
                // }
                continue;
              }
              if (!m_pim_task_manager.TaskStart(i, m_clk)) {
                continue;
              }
              m_send_buffer.enqueue(pim_launch_req);
              req_it = m_send_buffer.begin();
              request_found = true;
              req_buffer = &m_send_buffer;

              if (m_ctrl->m_channel_id == 0 && m_dram->vec2bankid(req_it->addr_vec) == 0) {
             // if (m_ctrl->m_channel_id == 0){
                printf("[%d] send pim launch request to bank %d, current read %d\n", m_clk, i, m_read_req_count_in_queue[m_dram->vec2bankid(req_it->addr_vec)]);
              }
              break;
            }
          }
          else if (m_pim_buffer.begin() -> type_id == Request::Type::PIMBarrier){
            m_pim_buffer.remove(m_pim_buffer.begin());
          }
        }

        //if request still not found, send polling:
        if (! request_found) {
          if (s_polling_counter > m_polling_interval && !m_pim_task_manager.isVoid()) {
            AddrVec_t polling_addr_vec = {m_ctrl->m_channel_id, s_polling_rank_idx, -1, -1, -1, -1};
            Request polling_req(polling_addr_vec, m_polling_req_id);
            polling_req.final_command = m_dram->m_request_translations(polling_req.type_id);
            polling_req.command = polling_req.final_command;
            if (m_dram->check_ready(polling_req.command, polling_req.addr_vec)) {
                m_send_buffer.enqueue(polling_req);
                req_it = m_send_buffer.begin();
                request_found = true;
                req_buffer = &m_send_buffer;
                //update task manager
                int rank_bank_num = m_bank_num / m_rank_num;
                for (int i = rank_bank_num * s_polling_rank_idx; i < rank_bank_num * (s_polling_rank_idx + 1); i++) {
                  if (m_pim_task_manager.poll(i, m_clk)){
                    int ra, bg, ba;
                    std::tie(ra, bg, ba) = bank2vec(i % m_bank_num);
                    AddrVec_t pim_finish_addr_vec = {m_ctrl->m_channel_id, ra, bg, ba, 0, 0};
                    m_dram->set_pim_finish(pim_finish_addr_vec);
                  }
                }
                //printf("\t issue polling request\n");

                // update polling counter
                s_polling_rank_idx ++;
                s_polling_counter = 0;
                if (s_polling_rank_idx >= m_rank_num) {
                  s_polling_rank_idx = 0;
                }
            }
          }
          if (m_pim_task_manager.CheckTaskEnd() && m_pim_buffer.begin()->type_id == Request::Type::PIMTask){
              if (m_ctrl->m_channel_id == 0) {
            printf("[%d] PIM Task Finish!\n", m_clk);
              }
            m_pim_task_manager.Reset();
            m_pim_buffer.remove(m_pim_buffer.begin());
          }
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
          if (m_ctrl->m_channel_id == 0 && bank_idx == 0) {
            // printf("[%d] arbiter send, Read request count in queue: %d\n", m_clk, m_read_req_count_in_queue[bank_idx]);
          }
          return true;
        } else if (req.type_id == Request::Type::Write) {
          m_write_req_count_in_queue[bank_idx]++;
          return true;
        }
        m_bank_idle_since[bank_idx] = 0;
      }
      else if(req.type_id < Request::Type::RequestTypeLen){
        bool res = m_pim_buffer.enqueue(req);
        if (m_ctrl->m_channel_id == 0 && (req.type_id == Request::Type::PIMTask || req.type_id == Request::Type::PIMBarrier || m_dram->vec2bankid(req.addr_vec) == 0)) {
          // std::stringstream ss; 
          // for (int i = 0; i < req.addr_vec.size(); i++) {
          //   ss << req.addr_vec[i] << " ";
          // }
          //printf("\tpim buffer enqueue, pointer 0x%x, buffer_pointer 0x%p, %s, size %d\n", &req, &m_pim_buffer, ss.str().c_str(), m_pim_buffer.size());
          //printf("\tpim buffer enqueue, %s, size %d\n", ss.str().c_str(), m_pim_buffer.size());
        }
        return res;
      }
      return false;
    }

    std::tuple<int, int, int> bank2vec(int bank_idx) {
      int ra = bank_idx / (m_org[1] * m_org[2]);
      int bg = (bank_idx % (m_org[1] * m_org[2])) / m_org[2];
      int ba = bank_idx % m_org[2];
      return {ra, bg, ba};
    }

    int vec2bank(int ra, int bg, int ba) {
      return ra * (m_org[1] * m_org[2]) + bg * m_org[2] + ba;
    }

    bool busy() override {
      return m_pim_buffer.size() > 0 || m_send_buffer.size() > 0;
    }

};

}       // namespace Ramulator
