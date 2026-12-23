#include <vector>
#include <unordered_map>
#include <limits>
#include <random>
#include <filesystem>
#include <fstream>

#include "base/live_agent.h"
#include "dram_controller/pim_controller.h"
#include "dram_controller/pim_scheduler.h"
#include "dram_controller/pim_plugin.h"
#include "dram_controller/queue_analizer.h"
#include "dram_controller/impl/plugin/pim/pim_task_manager_single_bank.h"
#define DEBUG_BANK 0

namespace Ramulator {

class PIMArbiter_CPUFirstO3Predict final: public IPIMControllerPlugin, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IPIMControllerPlugin, PIMArbiter_CPUFirstO3Predict, "PIMArbiter_CPUFirstO3Predict", "Arbiter for PIM scheduling, in order.")
  friend class PIMDRAMController;
  private:
    IQueueAnalizer* m_analizer = nullptr;
    Clk_t m_clk = 0;
    IPIMDRAM* m_dram = nullptr;
    IPIMScheduler* m_scheduler = nullptr;
    ReqBuffer m_pim_buffer;               // PIM request buffer
    ReqBuffer m_send_buffer;
    ReqBuffer m_pim_io_buffer;
    AddrVec_t m_org;
    std::string m_pim_task_file_name;
    std::ofstream m_pim_task_file;
    Clk_t m_polling_interval = 50;
    Clk_t s_polling_counter = 0;
    Clk_t m_idle_threshold = 50;
    int s_polling_rank_idx = 0;
    int m_bank_num;
    int m_rank_num;
    int m_rank_bank_num;
    Clk_t m_early_stop = 0;
    Clk_t m_refresh_finish_cycle = -1;

    Clk_t m_debug_param = 0;

    // pim command id
    int m_pim_pause_req_id = -1;
    int m_pim_pause_long_req_id = -1;
    int m_pim_launch_req_id = -1;
    int m_polling_req_id = -1;

    // buffer status
    std::vector<int> m_read_req_count_in_queue;
    std::vector<int> m_write_req_count_in_queue;
    std::vector<int> m_act_req_count_in_queue;

    //pim task status
    PIMTaskManagerSingleBank m_pim_task_manager;
    int m_pim_data_width = 64;
    std::vector<Clk_t> m_bank_idle_since;
    std::vector<AddrVec_t> m_paused_banks;

    int s_block_pause_count = 0;

    Clk_t m_io_wait_cycles = 0;

    // timing valse
    Clk_t m_min_pim_task;

    // CPU writes: PIM transfers wait while a CPU write whose row is open has not sent its data. After a PIM transfer, the
    // write has to wait longer than the next transfer, so back-to-back transfers would lock it out.
    bool m_hold_for_writes = false;
    bool transfers_held() const { return m_hold_for_writes && m_ctrl->m_open_writes > 0; }

    // Live runs: the setting comes from the agent. nPTL is a timing of the DRAM model, read when a command is issued.
    long m_setting_version = 0;
    int m_nptl = 0;
    void live_update() {
      auto& agent = LiveAgent::get();
      if (!agent.enabled) return;
      m_dram->m_timing_vals("nPTL") = m_nptl;
      long pending = m_pim_buffer.size() + m_pim_io_buffer.size() + m_send_buffer.size() + m_paused_banks.size() + m_dram->busy();
      for (int b = 0; b < m_bank_num; b++) pending += !m_pim_task_manager.isVoid(b);
      agent.pim_pending[m_ctrl->m_channel_id] = pending;
      if (agent.version != m_setting_version){
        m_setting_version = agent.version;
        m_analizer->set_knobs(agent.setting.pred_th, agent.setting.bus_th, agent.setting.io_send_interval);
        m_idle_threshold = agent.setting.idle_threshold;
        m_nptl = agent.setting.nPTL;
      }
    }

    // Log of the PIM loads and stores issued in each window of DRAM cycles
    std::string m_window_log_name;
    std::FILE* m_window_log = nullptr;
    Clk_t m_window_len = 4000;
    long m_window_count = 0;

  public:
    void init() override {
      m_pim_task_file_name = param<std::string>("pim_task_file_name").desc("The name of the pim task file").default_val("pim_task.txt");
      //m_pim_data_width = param<int>("pim_data_width").desc("The width of the pim data").default_val(64);
      m_polling_interval = param<Clk_t>("polling_interval").desc("The interval of polling").default_val(50);
      m_idle_threshold = param<Clk_t>("idle_threshold").desc("The threshold of idle time").default_val(50);
      m_hold_for_writes = param<bool>("hold_for_writes").desc("PIM transfers wait for a CPU write whose row is open").default_val(false);
      m_window_log_name = param<std::string>("window_log").desc("Path prefix of a log of PIM loads and stores per window (empty: off)").default_val("");
      m_window_len = param<Clk_t>("window_len").desc("Length of these windows").default_val(4000);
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

      m_analizer = cast_parent<IPIMDRAMController>()->m_queue_analizer;


      m_pim_data_width = m_dram->m_pim_bitwidth;
      m_pim_task_manager.setup(m_bank_num, m_dram->m_timing_vals("nRPpb") + m_dram->m_timing_vals("nRCD") , m_pim_data_width, n_co);
      m_pim_task_manager.m_channel_id = channel_id;
      m_pim_task_manager.ResetAll();
      m_read_req_count_in_queue.resize(m_bank_num, 0);
      m_write_req_count_in_queue.resize(m_bank_num, 0);
      m_act_req_count_in_queue.resize(m_bank_num, 0);
      m_bank_idle_since.resize(m_bank_num, 0);
      m_pim_buffer.max_size = 128; //512*3 + 32;
      m_pim_io_buffer.max_size = 128; //512*3 + 32;

      //update reqid
      m_pim_pause_req_id = m_dram->m_requests("pim-pause");
      m_pim_pause_long_req_id = m_dram->m_requests("pim-pause-long");
      m_pim_launch_req_id = m_dram->m_requests("pim-launch");
      m_polling_req_id = m_dram->m_requests("pim-polling");

      m_min_pim_task = m_dram->m_timing_vals("nRPpb") + m_dram->m_timing_vals("nRCD") + m_dram->m_timing_vals("nCCD") + m_dram->m_timing_vals("nPTPL");

      m_nptl = m_dram->m_timing_vals("nPTL");
      if (!m_window_log_name.empty()) m_window_log = std::fopen((m_window_log_name + "_ch" + std::to_string(channel_id) + ".txt").c_str(), "w");

      register_stat(s_block_pause_count).name("block_pause_count_" + std::to_string(channel_id));
    };

    void update_tick(bool& request_found, ReqBuffer::iterator& req_it, ReqBuffer*& req_buffer) override {
      m_clk ++;
      s_polling_counter ++;
      live_update();
      if (m_window_log && m_clk % m_window_len == 0){
        std::fprintf(m_window_log, "%ld %ld\n", (long)m_clk, m_window_count);
        m_window_count = 0;
      }

      bool need_pause = false;
      bool FLAG = false;
      if (request_found){ // if it is a pause request, update the task manager
        if (req_it->command == m_dram->m_commands("PIMPS") || req_it->command == m_dram->m_commands("PIMPS_L")){
          // update task_manager states
          int bank_idx = m_dram->vec2bankid(req_it->addr_vec);
          if (m_pim_task_manager.AlreadyStarted(bank_idx)){ // if the pause is a programmable pause, then set task pause
            m_pim_task_manager.TaskPause(bank_idx, m_clk);
            s_block_pause_count ++;
            need_pause = true;
          }
          else{ // save the paused task
            if (req_it->type_id == Request::Type::Read){
              int tobeissue = m_analizer->predict(*req_it, m_clk);
              int n_prepare_latency = m_dram->m_timing_vals("nRPpb") + m_dram->m_timing_vals("nRCD") + m_dram->m_timing_vals("nCCD");
              if (m_ctrl->m_channel_id == 0 && m_dram->vec2bankid(req_it->addr_vec) == DEBUG_BANK){
              m_analizer->debug_print(tobeissue, n_prepare_latency, m_clk);
              }
            }
            std::vector<int> vec(req_it->addr_vec);
            m_paused_banks.push_back(vec);
            s_block_pause_count ++;
          }
        }
        if (req_it->command == m_dram->m_commands("PRE")){
          if (req_it->type_id == Request::Type::Read){
            int bank_idx = m_dram->vec2bankid(req_it->addr_vec);
            // check whether it is a hallucination precharge caused by frfcfs
            int n_prepare_latency =  m_dram->m_timing_vals("nRPpb") + m_dram->m_timing_vals("nRCD");
            int tobeissue = m_analizer->predict(*req_it, m_clk);
            if (m_ctrl->m_channel_id == 0 && m_dram->vec2bankid(req_it->addr_vec) == DEBUG_BANK){
              m_analizer->debug_print(tobeissue, n_prepare_latency, m_clk);
            }
          }
        }
        else if (req_it->command == m_dram->m_commands("ACT-1")){
          if (req_it->type_id == Request::Type::Read){
            int bank_idx = m_dram->vec2bankid(req_it->addr_vec);
            // check whether it is a hallucination precharge caused by frfcfs
            int n_prepare_latency = m_dram->m_timing_vals("nRCD");
            int tobeissue = m_analizer->predict(*req_it, m_clk);
            if (m_ctrl->m_channel_id == 0 && m_dram->vec2bankid(req_it->addr_vec) == DEBUG_BANK){
              m_analizer->debug_print(tobeissue, n_prepare_latency, m_clk);
            }
          }
        }
        else if (req_it->command == m_dram->m_commands("RD64") || req_it->command == m_dram->m_commands("WR64")){
          if (!transfers_held() && m_analizer->predict_bus(*req_it, m_clk) == 2){
            std::vector<bool> bced(m_bank_num, false);
            for (auto req_it_temp = m_pim_io_buffer.begin(); req_it_temp != m_pim_io_buffer.end(); req_it_temp++){
              if (is_barrier_req(req_it_temp->type_id)) break;
              if (bced[m_dram->vec2bankid(req_it_temp->addr_vec)]) continue;
              bced[m_dram->vec2bankid(req_it_temp->addr_vec)] = true;
              if (is_pim_reg_io_req(req_it_temp->type_id)){
                // if (m_clk == 26476  && m_ctrl->m_channel_id == 0){
                  // printf("[%d] %d\n", m_clk, m_pim_io_buffer);
                // }
                if (!m_ctrl->m_priority_req_count > 0){
                  request_found = false;
                  FLAG = true;
                }
                break;
              }
            }
          }
        }
      }


      if (request_found) {
        if (!need_pause) {
          update_req_counter(true, req_it);
        }
      }
      else{
        // if need refresh, do not send pim cmd
        if (m_ctrl->m_priority_req_count > 0)  return;

        // issue pim rwls/pim task
        if (!request_found){
          //means no bank is blocked

          // int can_send_io_req = m_analizer->predict_bus(m_clk);

          // send mem bus req in priority
          int all_rank_checked = 0;
          int all_bank_checked = 0;
          std::vector<bool> rank_checked(m_rank_num, false);
          std::vector<bool> bank_counter(m_bank_num, false);
          
          // first round: find ready broadcast to send
          int i = 0;
          for (auto req_it_temp = m_pim_io_buffer.begin(); req_it_temp != m_pim_io_buffer.end(); req_it_temp++, i ++) {
            if (all_rank_checked == m_rank_num) break;
            if (all_bank_checked == m_bank_num) break;
            if (is_barrier_req(req_it_temp->type_id)) break;
            if (rank_checked[req_it_temp->addr_vec[m_dram->m_levels("rank")]]) continue; // skip if this cmd have rank cmd before it

            // make sure that the order of broadcast and write_reg of each rank
            if (is_broadcast_req(req_it_temp->type_id)){
              //skip if there is still reg store before it
              int rank_idx = req_it_temp->addr_vec[m_dram->m_levels("rank")];
              int rank_start_bank = rank_idx * m_rank_bank_num;
              if (std::any_of(bank_counter.begin() + rank_start_bank, bank_counter.begin() + rank_start_bank + m_rank_bank_num, [](bool x) { return x; })) continue;

              rank_checked[req_it_temp->addr_vec[m_dram->m_levels("rank")]] = true;
              all_rank_checked ++;

              // if (!can_send_io_req) continue;
              if (transfers_held() || !m_analizer->predict_bus(*req_it_temp, m_clk)) continue;
              // try to send
              req_it_temp->command = m_dram->get_preq_command(req_it_temp->final_command, req_it_temp->addr_vec);
              if (m_dram->check_ready(req_it_temp->command, req_it_temp->addr_vec)) {
                request_found = true;
                req_buffer = &m_pim_io_buffer;
                req_it = req_it_temp;
                return;
              }
              continue;
            }
            else{
              bank_counter[m_dram->vec2bankid(req_it_temp->addr_vec)] = true;
              all_bank_checked++;
              // only count and do not send
            }
          }
          
          bank_counter.assign(m_bank_num, false);
          all_bank_checked = 0;
          // if there is still pim task in the send buffer
          i = 0;
          for (auto req_it_temp = m_send_buffer.begin(); req_it_temp != m_send_buffer.end(); req_it_temp++, i ++) {
            int bank_idx = m_dram->vec2bankid(req_it_temp->addr_vec);
            if (all_bank_checked == m_bank_num) break;
            if (bank_counter[bank_idx]) continue;
            bank_counter[bank_idx] = true;
            all_bank_checked++;
      
            if (m_act_req_count_in_queue[bank_idx] > 0 || m_read_req_count_in_queue[bank_idx] > 0) continue;
            if (m_clk - m_bank_idle_since[bank_idx] < m_idle_threshold) continue;
            req_it_temp->command = m_dram->get_preq_command(req_it_temp->final_command, req_it_temp->addr_vec);
            if (m_dram->check_ready(req_it_temp->command, req_it_temp->addr_vec)) {
              request_found = true;
              req_buffer = &m_send_buffer;
              req_it = req_it_temp;
              return;
            }
          }


          // if there is still paused request
          for (int i = 0; i < m_paused_banks.size(); i++){
            auto bank_vec = m_paused_banks[i];
            if (m_dram->have_paused_req(bank_vec)){
              int bank_idx = m_dram->vec2bankid(bank_vec);
              if (all_bank_checked == m_bank_num) break;
              if (bank_counter[bank_idx]) continue; 
              bank_counter[bank_idx] = true;
              all_bank_checked ++;

              // if (m_act_req_count_in_queue[bank_idx] > 0 || m_read_req_count_in_queue[bank_idx] > 0) continue;
              if (m_act_req_count_in_queue[bank_idx] > 0) continue;
              if (m_read_req_count_in_queue[bank_idx] > 0) {
                int tobeissue = m_analizer->predict(bank_idx, m_dram->m_commands("PRE"), m_clk);
                if (tobeissue <= m_min_pim_task){
                  continue;
                }
              }
              if (m_clk - m_bank_idle_since[bank_idx] < m_idle_threshold) continue;
              int req_id = m_dram->get_paused_req_id(bank_vec);
              int row_id = m_dram->get_paused_req_row(bank_vec);
              if (insert_req(req_it, req_buffer, req_id, bank_idx, row_id, true, true)){
                request_found = true;
                m_paused_banks.erase(std::next(m_paused_banks.begin(), i));
                return;
              }
            }
            else{
              m_paused_banks.erase(std::next(m_paused_banks.begin(), i));
            }
          }

          std::vector<bool> bank_counter_for_io(m_bank_num, false);
          int all_bank_checked_for_io = 0;
          // second round of mem bus queue, find ready store reg to send
          i = 0;
          for (auto req_it_temp = m_pim_io_buffer.begin(); req_it_temp != m_pim_io_buffer.end(); req_it_temp++, i ++) {
            if (all_rank_checked == m_rank_num) break;
            //if (all_bank_checked == m_bank_num) break;
            if (is_barrier_req(req_it_temp->type_id)) break;
            if (rank_checked[req_it_temp->addr_vec[m_dram->m_levels("rank")]]) continue; // skip if this cmd have rank cmd before it

            // make sure that the order of broadcast and write_reg of each rank
            if (is_broadcast_req(req_it_temp->type_id)) continue;
            else{
              int bank_idx = m_dram->vec2bankid(req_it_temp->addr_vec);
              if (is_pim_reg_io_req(req_it_temp->type_id) && bank_counter_for_io[bank_idx]) continue;
              bank_counter_for_io[bank_idx] = true;
              all_bank_checked_for_io++;
              
              if (m_clk - m_bank_idle_since[bank_idx] < m_idle_threshold) continue;
              if (! is_pim_reg_io_req(req_it_temp->type_id)){
                if (bank_counter[bank_idx]) continue;
                bank_counter[bank_idx] = true;
                all_bank_checked++;
                // if (m_act_req_count_in_queue[bank_idx] > 0 || m_read_req_count_in_queue[bank_idx] > 0) continue;
                if (m_act_req_count_in_queue[bank_idx] > 0) continue;
                if (m_read_req_count_in_queue[bank_idx] > 0) {
                  int bank_idx = m_dram->vec2bankid(req_it_temp->addr_vec);
                  int tobeissue = m_analizer->predict(bank_idx, m_dram->m_commands("PRE"), m_clk);
                  if (tobeissue <= m_min_pim_task){
                    continue;
                  }
                }
              }
              
              // if (is_pim_reg_io_req(req_it_temp->type_id) && ! can_send_io_req) continue;
              if (is_pim_reg_io_req(req_it_temp->type_id) && (transfers_held() || !m_analizer->predict_bus(*req_it_temp, m_clk))) continue;
              // if there is a read / act in the same rank, do not send pim write!
              // if (!m_ctrl->m_is_write_mode) {
              //   int bank_num_per_rank = m_bank_num / m_rank_num;
              //   int rank_idx = req_it_temp->addr_vec[m_dram->m_levels("rank")];
              //   bool is_read_in_same_rank = false;
              //   if (req_it_temp->type_id == Request::Type::PIMWrite){
              //     for (int i = rank_idx * bank_num_per_rank; i < (rank_idx + 1) * bank_num_per_rank; i++) {
              //       if (m_read_req_count_in_queue[i] > 0 ) {
              //         is_read_in_same_rank = true;
              //         break;
              //       }
              //     }
              //     if (is_read_in_same_rank) {
              //       continue;
              //     }
              //   }
              // }
              req_it_temp->command = m_dram->get_preq_command(req_it_temp->final_command, req_it_temp->addr_vec);

              if (m_dram->check_ready(req_it_temp->command, req_it_temp->addr_vec)) {

                  request_found = true;
                  req_buffer = &m_pim_io_buffer;
                  req_it = req_it_temp;
                  return;
              }
            }
          }

          // strategy:
          // 

          // send pim readwrite / loadstore / pimtask, only when one bank's queue is empty
          if (m_pim_buffer.begin() -> type_id != Request::Type::PIMBarrier &&  all_bank_checked != m_bank_num) {
            int j = 0;
            for (auto req_it_temp = m_pim_buffer.begin(); req_it_temp != m_pim_buffer.end(); req_it_temp++, j ++) {
              if (req_it_temp -> type_id == Request::Type::PIMBarrier) break; // if touch a barrier, do not process following reqs.
              int bank_idx = m_dram->vec2bankid(req_it_temp->addr_vec);

              // only check the first one of a bank
              if (all_bank_checked == m_bank_num) break;
              if (bank_counter[bank_idx]) continue; 
              bank_counter[bank_idx] = true;
              all_bank_checked ++;

              if (m_dram->is_pim_mode(req_it_temp->addr_vec)) continue;
              if (!req_it_temp->type_id == Request::Type::PIMWriteReg && !req_it_temp->type_id == Request::Type::PIMBroadcastReg && m_clk - m_bank_idle_since[bank_idx] < m_idle_threshold) continue;


              if (req_it_temp->type_id == Request::Type::PIMTask) { // if the first req is a pim task, process manager (launch)
                if (m_pim_task_manager.isVoid(bank_idx)){
                  m_pim_task_manager.NewTask(bank_idx, req_it_temp->addr);
                }
                if (m_act_req_count_in_queue[bank_idx] > 0  || ((m_ctrl->m_is_write_mode && m_write_req_count_in_queue[bank_idx] != 0)||(! m_ctrl->m_is_write_mode && m_read_req_count_in_queue[bank_idx] != 0))){
                  continue;
                }
                if (m_pim_task_manager.AlreadyStarted(bank_idx)) continue;
                if (insert_req(req_it, req_buffer, m_pim_launch_req_id, bank_idx)){
                  m_pim_task_manager.TaskStart(bank_idx, m_clk);
                  request_found = true;
                  break;
                }
              }
              
              // otherwise, it is a PIMRW/PIMLS
              int is = 0;
              for (auto req_it_temp_send = m_send_buffer.begin(); req_it_temp_send != m_send_buffer.end(); req_it_temp_send++, is ++) {
                // if send buffer has the same bank, do not send
                if (m_dram->vec2bankid(req_it_temp_send->addr_vec) == bank_idx) {
                  continue;
                }
              }
              req_it_temp->command = m_dram->get_preq_command(req_it_temp->final_command, req_it_temp->addr_vec);
              if (! m_dram->check_ready(req_it_temp->command, req_it_temp->addr_vec)) continue;
              if (m_act_req_count_in_queue[bank_idx] > 0) continue;
              if (m_read_req_count_in_queue[bank_idx] > 0) {
                int bank_idx = m_dram->vec2bankid(req_it_temp->addr_vec);
                int tobeissue = m_analizer->predict(bank_idx, m_dram->m_commands("PRE"), m_clk);
                if (tobeissue <= m_min_pim_task){
                  continue;
                }
              }
              // if there is a read / act in the same rank, do not send pim write!
              // if (!m_ctrl->m_is_write_mode) {
              //   int bank_num_per_rank = m_bank_num / m_rank_num;
              //   int rank_idx = req_it_temp->addr_vec[m_dram->m_levels("rank")];
              //   bool is_read_in_same_rank = false;
              //   if (req_it_temp->type_id == Request::Type::PIMWrite){
              //     for (int i = rank_idx * bank_num_per_rank; i < (rank_idx + 1) * bank_num_per_rank; i++) {
              //       if (m_read_req_count_in_queue[i] > 0 ) {
              //         is_read_in_same_rank = true;
              //         break;
              //       }
              //     }
              //     if (is_read_in_same_rank) {
              //       continue;
              //     }
              //   }
              // }
              req_it = req_it_temp;
              request_found = true;
              req_buffer = &m_pim_buffer;
              if ((req_it->type_id == Request::Type::PIMLoad || req_it->type_id == Request::Type::PIMStore) && req_it->command == req_it->final_command) m_window_count ++;
              break;
            }
          }
          else if (m_pim_buffer.begin() -> type_id == Request::Type::PIMBarrier && m_pim_io_buffer.begin()->type_id == Request::Type::PIMBarrier){
            m_pim_buffer.remove(m_pim_buffer.begin());
            m_pim_io_buffer.remove(m_pim_io_buffer.begin());
          }
        }

        //if request still not found, send polling:
        if (! request_found) {
          if (s_polling_counter > m_polling_interval && !m_pim_task_manager.isAllVoid()) {
            int rank_start_bank_idx = s_polling_rank_idx * m_rank_bank_num;
            if (insert_req(req_it, req_buffer, m_polling_req_id, rank_start_bank_idx)) {
              request_found = true;
              //update task manager
              for (int i = rank_start_bank_idx; i < m_rank_bank_num + rank_start_bank_idx; i++) {
                if (!m_pim_task_manager.isVoid(i) && m_pim_task_manager.poll(i, m_clk)){
                  int ra, bg, ba;
                  std::tie(ra, bg, ba) = m_dram->bankid2vec(i % m_bank_num);
                  AddrVec_t pim_finish_addr_vec = {m_ctrl->m_channel_id, ra, bg, ba, 0, 0};
                  m_dram->set_pim_finish(pim_finish_addr_vec);
                  m_pim_task_manager.Reset(i);
                  //remove the taks
                  for (auto it_req_tmp = m_pim_buffer.begin(); it_req_tmp != m_pim_buffer.end(); it_req_tmp ++){
                    if (it_req_tmp->type_id == Request::Type::PIMTask && m_dram->vec2bankid(it_req_tmp->addr_vec) == i){
                      //assert(it_req_tmp->type_id == Request::Type::PIMTask);
                      m_pim_buffer.remove(it_req_tmp);
                      break;
                    }
                  }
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
        }

      }


      // update bank status
      
    }

    void finalize() override {
  
    }

    bool update_send(const Request& req) override {
      if (is_normal_req(req.type_id)){
        int bank_idx = m_dram->vec2bankid(req.addr_vec);
        if (req.type_id == Request::Type::Read) {
          m_read_req_count_in_queue[bank_idx]++;
          return true;
        } else if (req.type_id == Request::Type::Write) {
          m_write_req_count_in_queue[bank_idx]++;
          return true;
        }
        m_bank_idle_since[bank_idx] = 0;
      }
      else if (is_pim_mem_bus_req(req.type_id) || is_pim_reg_ls_req(req.type_id)){
        bool res = m_pim_io_buffer.enqueue(req);
        return res;
      }
      else if(is_barrier_req(req.type_id)){
        bool res = m_pim_buffer.enqueue(req);
        if (!res) return res;
        res &= m_pim_io_buffer.enqueue(req);
        if (!res) m_pim_buffer.remove(std::prev(m_pim_buffer.end(), 1));
        return res;
      }
      else if(req.type_id < Request::Type::RequestTypeLen){
        bool res = m_pim_buffer.enqueue(req);
        return res;
      }
      return false;
    }


    bool busy() override {
      return m_pim_buffer.size() > 0 || m_send_buffer.size() > 0 || m_paused_banks.size() > 0 || m_pim_io_buffer.size() > 0 || !m_pim_task_manager.isAllVoid();
    }

    bool insert_req(ReqBuffer::iterator & req_it, ReqBuffer*& req_buffer, const int& req_id, const int& bank_idx, const int& row = 0, const bool& is_final_command=false, const bool& have_prequest = false){
      int ra, bg, ba;
      std::tie(ra, bg, ba) = m_dram->bankid2vec(bank_idx);

           
      AddrVec_t addr_vec = {m_ctrl->m_channel_id, ra, bg, ba, row, 0};
      Request req_send(addr_vec, req_id);
      if (! is_final_command){
        req_send.final_command = m_dram->m_request_translations(req_send.type_id);
      }
      else{
        req_send.final_command = req_id;
      }
      if (have_prequest){
          req_send.command = m_dram->get_preq_command(req_send.final_command, req_send.addr_vec);
      }
      else{
        req_send.command = req_send.final_command;
      }
      if (!m_dram->check_ready(req_send.command, req_send.addr_vec)) {
        return false;
      }
      m_send_buffer.enqueue(req_send);
      //req_it = m_send_buffer.begin();
      req_it = std::next(m_send_buffer.begin(), m_send_buffer.size() - 1);
      req_buffer = &m_send_buffer;
      return true;
    }

    bool update_req_counter(bool send0_issue1, ReqBuffer::iterator req_it){
      if (send0_issue1 == true){//issue
        int bank_idx = m_dram->vec2bankid(req_it->addr_vec);
        if (req_it->type_id == Request::Type::Read || req_it->type_id == Request::Type::Write) {
          // Count per request: a request moves from the waiting to the activated requests with its first opening command, and
          // its final command removes it from the count that it is in. COSM chooses the count by the state of the bank. When
          // reads and writes interleave, the final command of one request can then lower the count of another one, a read that
          // was served stays counted, and PIM never runs in that bank again.
          if (m_dram->m_command_meta(req_it->command).is_opening){
            if (!req_it->arb_acted){
              req_it->arb_acted = true;
              m_act_req_count_in_queue[bank_idx] ++;
              if (req_it->type_id == Request::Type::Read) {
                m_read_req_count_in_queue[bank_idx]--;
              } else if (req_it->type_id == Request::Type::Write) {
                m_write_req_count_in_queue[bank_idx]--;
              }
            }
          }
          else if (req_it->command == req_it->final_command){
            if (req_it->arb_acted){
              m_act_req_count_in_queue[bank_idx] --;
            }
            else{
              if (req_it->type_id == Request::Type::Read) {
                m_read_req_count_in_queue[bank_idx]--;
              } else if (req_it->type_id == Request::Type::Write) {
                m_write_req_count_in_queue[bank_idx]--;
              }
            }  
            if (((m_ctrl->m_is_write_mode && m_write_req_count_in_queue[bank_idx] == 0)||(! m_ctrl->m_is_write_mode && m_read_req_count_in_queue[bank_idx] == 0))) {
              m_bank_idle_since[bank_idx] = m_clk;
            }
          }
        }
      }
      return true;
    }

    inline bool is_reg_req(const int& req_id){
      return req_id == Request::Type::PIMWriteReg || req_id == Request::Type::PIMBroadcastReg || req_id == Request::Type::PIMStoreReg;
    }

    inline bool is_reg_only_req(const int& req_id){
      return req_id == Request::Type::PIMWriteReg || req_id == Request::Type::PIMBroadcastReg;
    }

    inline bool is_pim_mem_bus_req(const int& req_id){
      return req_id == Request::Type::PIMWriteReg || req_id == Request::Type::PIMBroadcastReg || req_id == Request::Type::PIMReadReg || req_id == Request::Type::PIMWrite || req_id == Request::Type::PIMRead;
    }
    inline bool is_pim_reg_ls_req(const int& req_id){
      return req_id == Request::Type::PIMLoadReg || req_id == Request::Type::PIMStoreReg;
    }
    inline bool is_pim_reg_io_req(const int& req_id){
      return req_id == Request::Type::PIMReadReg || req_id == Request::Type::PIMWriteReg || req_id == Request::Type::PIMBroadcastReg;
    }
    inline bool is_bankonly_req(const int& req_id){
      return req_id == Request::Type::PIMLoad || req_id == Request::Type::PIMStore || req_id == Request::Type::PIMStoreReg || req_id == Request::Type::PIMTask;
    }
    inline bool is_barrier_req(const int& req_id){
      return req_id == Request::Type::PIMBarrier;
    }
    inline bool is_normal_req(const int& req_id){
      return req_id == Request::Type::Read || req_id == Request::Type::Write;
    }
    inline bool is_pim_read_write_req(const int& req_id){
      return req_id == Request::Type::PIMRead || req_id == Request::Type::PIMWrite;
    }
    inline bool is_broadcast_req(const int& req_id){
      return req_id == Request::Type::PIMBroadcastReg;
    }
  };

}       // namespace Ramulator
