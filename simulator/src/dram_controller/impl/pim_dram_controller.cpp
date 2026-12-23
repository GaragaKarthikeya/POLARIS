#include "dram_controller/pim_controller.h"
#include "memory_system/memory_system.h"

namespace Ramulator {



class PIMDRAMController final : public IPIMDRAMController, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IPIMDRAMController, PIMDRAMController, "PIMDRAMController", "A DRAM controller with PIM support.");
  private:
    std::deque<Request> pending;          // A queue for read requests that are about to finish (callback after RL)

    ReqBuffer m_active_buffer;            // Buffer for requests being served. This has the highest priority 
    ReqBuffer m_priority_buffer;          // Buffer for high-priority requests (e.g., maintenance like refresh).
    ReqBuffer m_read_buffer;              // Read request buffer
    ReqBuffer m_write_buffer;             // Write request buffer

    int m_bank_addr_idx = -1;

    float m_wr_low_watermark;
    float m_wr_high_watermark;
    //bool  m_is_write_mode = false;

    size_t s_row_hits = 0;
    size_t s_row_misses = 0;
    size_t s_row_conflicts = 0;
    size_t s_read_row_hits = 0;
    size_t s_read_row_misses = 0;
    size_t s_read_row_conflicts = 0;
    size_t s_write_row_hits = 0;
    size_t s_write_row_misses = 0;
    size_t s_write_row_conflicts = 0;
    size_t s_write_queue_hit = 0;

    size_t m_num_cores = 0;
    std::vector<size_t> s_read_row_hits_per_core;
    std::vector<size_t> s_read_row_misses_per_core;
    std::vector<size_t> s_read_row_conflicts_per_core;

    size_t s_num_read_reqs = 0;
    size_t s_num_write_reqs = 0;
    size_t s_num_other_reqs = 0;
    size_t s_queue_len = 0;
    size_t s_read_queue_len = 0;
    size_t s_write_queue_len = 0;
    size_t s_priority_queue_len = 0;
    float s_queue_len_avg = 0;
    float s_read_queue_len_avg = 0;
    float s_write_queue_len_avg = 0;
    float s_priority_queue_len_avg = 0;
    Clk_t s_last_clear_stats_cycle = 0;

    size_t s_read_latency = 0;
    float s_avg_read_latency = 0;
    int s_cmd_issue_cycle = 0;

    int m_bank_num = 0;
    Clk_t m_additional_read_latency = 0;

    Clk_t m_databus_last_leisure_cycle = 0;
    Clk_t s_databus_leisure_cycle = 0;
    Clk_t s_leisure_cycle = 0;
    Clk_t s_last_access_cycle = -1;


  public:
    void init() override {
      m_wr_low_watermark =  param<float>("wr_low_watermark").desc("Threshold for switching back to read mode.").default_val(0.2f);
      m_wr_high_watermark = param<float>("wr_high_watermark").desc("Threshold for switching to write mode.").default_val(0.8f);
      m_additional_read_latency = param<int>("additional_read_latency").desc("Additional read latency.").default_val(0);

      m_scheduler = create_child_ifce<IPIMScheduler>();
      m_refresh = create_child_ifce<IRefreshManager>();    
      m_rowpolicy = create_child_ifce<IRowPolicy>();    
      m_queue_analizer = create_child_ifce<IQueueAnalizer>();

      if (m_config["plugins"]) {
        YAML::Node plugin_configs = m_config["plugins"];
        for (YAML::iterator it = plugin_configs.begin(); it != plugin_configs.end(); ++it) {
          m_plugins.push_back(create_child_ifce<IPIMControllerPlugin>(*it));
        }
      }

    };

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {
      m_dram = memory_system->get_ifce<IPIMDRAM>();
      m_bank_addr_idx = m_dram->m_levels("bank");
      m_priority_buffer.max_size = 512*3 + 32; 
      int n_ra = m_dram->m_organization.count[m_dram->m_levels("rank")];
      int n_bg = m_dram->m_organization.count[m_dram->m_levels("bankgroup")];
      int n_ba = m_dram->m_organization.count[m_dram->m_levels("bank")];
      m_bank_num = n_ra * n_bg * n_ba;
      m_num_cores = frontend->get_num_cores();

      s_read_row_hits_per_core.resize(m_num_cores, 0);
      s_read_row_misses_per_core.resize(m_num_cores, 0);
      s_read_row_conflicts_per_core.resize(m_num_cores, 0);

      register_stat(s_row_hits).name("row_hits_{}", m_channel_id);
      register_stat(s_row_misses).name("row_misses_{}", m_channel_id);
      register_stat(s_row_conflicts).name("row_conflicts_{}", m_channel_id);
      register_stat(s_read_row_hits).name("read_row_hits_{}", m_channel_id);
      register_stat(s_read_row_misses).name("read_row_misses_{}", m_channel_id);
      register_stat(s_read_row_conflicts).name("read_row_conflicts_{}", m_channel_id);
      register_stat(s_write_row_hits).name("write_row_hits_{}", m_channel_id);
      register_stat(s_write_row_misses).name("write_row_misses_{}", m_channel_id);
      register_stat(s_write_row_conflicts).name("write_row_conflicts_{}", m_channel_id);

      for (size_t core_id = 0; core_id < m_num_cores; core_id++) {
        register_stat(s_read_row_hits_per_core[core_id]).name("read_row_hits_core_{}", core_id);
        register_stat(s_read_row_misses_per_core[core_id]).name("read_row_misses_core_{}", core_id);
        register_stat(s_read_row_conflicts_per_core[core_id]).name("read_row_conflicts_core_{}", core_id);
      }

      register_stat(s_num_read_reqs).name("num_read_reqs_{}", m_channel_id);
      register_stat(s_num_write_reqs).name("num_write_reqs_{}", m_channel_id);
      register_stat(s_num_other_reqs).name("num_other_reqs_{}", m_channel_id);
      register_stat(s_queue_len).name("queue_len_{}", m_channel_id);
      register_stat(s_read_queue_len).name("read_queue_len_{}", m_channel_id);
      register_stat(s_write_queue_len).name("write_queue_len_{}", m_channel_id);
      register_stat(s_priority_queue_len).name("priority_queue_len_{}", m_channel_id);
      register_stat(s_queue_len_avg).name("queue_len_avg_{}", m_channel_id);
      register_stat(s_read_queue_len_avg).name("read_queue_len_avg_{}", m_channel_id);
      register_stat(s_write_queue_len_avg).name("write_queue_len_avg_{}", m_channel_id);
      register_stat(s_priority_queue_len_avg).name("priority_queue_len_avg_{}", m_channel_id);

      register_stat(s_read_latency).name("read_latency_{}", m_channel_id);
      register_stat(s_avg_read_latency).name("avg_read_latency_{}", m_channel_id);
      register_stat(s_write_queue_hit).name("write_queue_hit_{}", m_channel_id);

      register_stat(s_cmd_issue_cycle).name("cmd_bdw_issue_cycle_{}", m_channel_id);
      register_stat(s_databus_leisure_cycle).name("data_bdw_leisure_cycle_{}", m_channel_id);
      register_stat(s_leisure_cycle).name("leisure_cycle_{}", m_channel_id);
    };

    bool send(Request& req) override {
      req.final_command = m_dram->m_request_translations(req.type_id);


      
      switch (req.type_id) {
        case Request::Type::Read: {
          s_num_read_reqs++;
          break;
        }
        case Request::Type::Write: {
          s_num_write_reqs++;
          break;
        }
        default: {
          s_num_other_reqs++;
          break;
        }
      }

      // Forward existing write requests to incoming read requests
      if (req.type_id == Request::Type::Read) {
        auto compare_addr = [req](const Request& wreq) {
          return wreq.addr == req.addr;
        };
        if (std::find_if(m_write_buffer.begin(), m_write_buffer.end(), compare_addr) != m_write_buffer.end()) {
          req.arrive = m_clk;
          // The request will depart at the next cycle
          req.depart = m_clk + 1;
          pending.push_back(req);
          s_write_queue_hit++;
          return true;
        }
      }

      // Else, enqueue them to corresponding buffer based on request type id
      bool is_success = false;
      req.arrive = m_clk;
      if (req.type_id == Request::Type::Read) {
        is_success = m_read_buffer.enqueue(req);
      } else if (req.type_id == Request::Type::Write) {
        is_success = m_write_buffer.enqueue(req);
      } else if (req.type_id < Request::Type::RequestTypeLen) {
        is_success = true;
        
      } else {
        throw std::runtime_error("Invalid request type!");
      }
      
      //sending pim req is responsed by plugins, update read/write req count in queue
      for (auto plugin : m_plugins) {
        is_success &= plugin->update_send(req);
      }
      m_scheduler->update_send(req);
      m_queue_analizer->update_send(req);

      if (!is_success) {
        // We could not enqueue the request
        req.arrive = -1;
        return false;
      }

      //       std::stringstream ss;
      // for (int i = 0; i < req.addr_vec.size(); i++) {
      //   ss << req.addr_vec[i] << " ";
      // }
    //   int bank_read_req_count = 0;
    //   //if (m_channel_id == 0 && m_dram->vec2bankid(req.addr_vec) == 0) {
    //   if (m_channel_id == 0 && (req.type_id == Request::Type::PIMTask || req.type_id == Request::Type::PIMBarrier || (m_dram->vec2bankid(req.addr_vec) == 0))) {
    //  //if (m_channel_id == 0 && (req.type_id == Request::Type::Read || req.type_id == Request::Type::Write)) { 
    //     for (auto rit = m_read_buffer.begin(); rit != m_read_buffer.end(); rit++){
    //       if (m_dram->vec2bankid(rit->addr_vec) == 0){
    //         bank_read_req_count++;
    //       }
    //     }
     // printf("[MC %d] [%d] Sending request: (type %d) %s\n", m_channel_id, m_clk, req.type_id, ss.str().c_str());
      //printf("[MC %d] [%d] Sending request: (type %d) %s, bank read req count %d\n", m_channel_id, m_clk, req.type_id, ss.str().c_str(), bank_read_req_count);
    //  }
      //else{
        //printf("\t\t[MC %d] Sending request: (%d) %s\n", m_clk, req.type_id, ss.str().c_str());
      //}

      return true;
    };

    bool priority_send(Request& req) override {
      req.final_command = m_dram->m_request_translations(req.type_id);

      bool is_success = false;
      is_success = m_priority_buffer.enqueue(req);
      return is_success;
    }

    void tick() override {
      m_clk++;

        m_scheduler->m_debug = false;

      if (m_read_buffer.size() == 0 && m_active_buffer.size() == 0 && m_priority_buffer.size() == 0){
        if (m_clk - s_last_access_cycle > m_dram->m_timing_vals("nBL64") || s_last_access_cycle == -1){
          s_leisure_cycle ++;
        }
      }


      //if (m_clk > 100000){
      //  exit(0);
      //}

      // Update statistics
      s_queue_len += m_read_buffer.size() + m_write_buffer.size() + m_priority_buffer.size() + pending.size();
      s_read_queue_len += m_read_buffer.size() + pending.size();
      s_write_queue_len += m_write_buffer.size();
      s_priority_queue_len += m_priority_buffer.size();

      // 1. Serve completed reads
      serve_completed_reads();

      m_refresh->tick();
      m_scheduler->tick();
      m_priority_req_count = m_priority_buffer.size();
      m_read_req_count = m_read_buffer.size();
      m_write_req_count = m_write_buffer.size();
      m_active_req_count = m_active_buffer.size();

      // 2. Try to find a request to serve.
      ReqBuffer::iterator req_it;
      ReqBuffer* buffer = nullptr;
      bool request_found = schedule_request(req_it, buffer);

      // 2.1 Take row policy action
      m_rowpolicy->update(request_found, req_it);

      // 3. Update all plugins
      for (auto plugin : m_plugins) {
        plugin->update_tick(request_found, req_it, buffer);
        if (plugin->m_state_info.size()!= 0){
          m_scheduler->update_state_info(plugin->m_state_info);
        }
      }


      // 4. Finally, issue the commands to serve the request
      if (request_found) {
        // If we find a real request to serve
        if (req_it->is_stat_updated == false) {
          update_request_stats(req_it);
        }
        m_dram->issue_command(req_it->command, req_it->addr_vec);
        s_cmd_issue_cycle ++;

        m_scheduler->update_issued_request(req_it);
        m_queue_analizer->update_issue(*req_it, m_clk);

        std::stringstream ss;
        for (int i = 0; i < req_it->addr_vec.size(); i++) {
          ss << req_it->addr_vec[i] << " ";
        }
        //if (m_channel_id == 0 &&  m_dram->vec2bankid(req_it->addr_vec) == 0) {
        //if(true){
        //if (m_channel_id == 0 && req_it->command != 24) {
        // if (m_channel_id == 0 && req_it->final_command  == req_it->command){
        if (m_channel_id == 0){
          if (m_dram->vec2bankid(req_it->addr_vec) != 0){ 
            goto skip;
            // if ((req_it->type_id != Request::Type::Read && req_it->type_id != Request::Type::Write )) goto skip;
            if (req_it->command != req_it->final_command) goto skip;
            // if ((req_it->type_id != Request::Type::Read && req_it->type_id != Request::Type::Write ) || req_it->command != req_it->final_command) goto skip;
            // if ((req_it->type_id != Request::Type::Read && req_it->type_id != Request::Type::Write && req_it->type_id != Request::Type::PIMWriteReg && req_it->type_id != Request::Type::PIMReadReg)) goto skip;
            // if ((req_it->type_id != Request::Type::Read && req_it->type_id != Request::Type::Write && req_it->type_id != Request::Type::PIMWriteReg && req_it->type_id != Request::Type::PIMReadReg) || req_it->command != req_it->final_command) goto skip;
            // if ((req_it->type_id != Request::Type::Read && req_it->type_id != Request::Type::Write && (req_it->command <= 13 || req_it->command >= 27)) || req_it->command != req_it->final_command) goto skip;
            printf("\t\t");
            if (req_it->command != req_it->final_command) printf("\t\t");
            // goto skip;
          }
        //if (m_channel_id == 0 && req_it->addr_vec[0] == 0 && req_it->addr_vec[1] == 1 && req_it->addr_vec[2] == 0 && req_it->addr_vec[3] == 0) {
          // std::string from_queue = "none_queue";
          // if (buffer == &m_read_buffer){
          //   from_queue = "read_queue";
          // } else if (buffer == &m_write_buffer){
          //   from_queue = "write_queue";
          // } else if (buffer == &m_priority_buffer){
          //   from_queue = "priority_queue";
          // } else if (buffer == &m_active_buffer){
          //   from_queue = "active_buffer";
          // }
          // int serial =  std::distance(buffer->begin(), req_it);
          // printf("[MC %d] [%d] Issuing command: (%d, %d, %d) %s (%d), send at: %d, serial = %d from queue %s\n", m_channel_id, m_clk, req_it->type_id, req_it->command, req_it->final_command, ss.str().c_str(), m_dram->vec2bankid(req_it->addr_vec), req_it->arrive, serial, from_queue.c_str());
          // int bank_read_req_count = 0;
          // for (auto rit = m_read_buffer.begin(); rit != m_read_buffer.end(); rit++){
          //   if (m_dram->vec2bankid(rit->addr_vec) == 0){
          //     bank_read_req_count++;
          //   }
              
          // }
          // int serial =  std::distance(buffer->begin(), req_it);
          printf("[MC %d] [%d] Issuing command: (%d, %d, %d) %s (%d), send at: %d addr 0x%x\n", m_channel_id, m_clk, req_it->type_id, req_it->command, req_it->final_command, ss.str().c_str(), m_dram->vec2bankid(req_it->addr_vec), req_it->arrive, req_it->vaddr);
        }
        skip:
        //else{
          //printf("\t\t[MC %d] [%d] Issuing command: (%d, %d, %d) %s, req_it 0x%x, buffer 0x%p\n", m_channel_id, m_clk, req_it->type_id, req_it->command, req_it->final_command, ss.str().c_str(), req_it, buffer);
        //}

        // If we are issuing the last command, set depart clock cycle and move the request to the pending queue
        if (req_it->command == req_it->final_command) {
          if (req_it->type_id == Request::Type::Read || req_it->type_id == Request::Type::Write || req_it->type_id == Request::Type::PIMRead || req_it->type_id == Request::Type::PIMWrite || req_it->type_id == Request::Type::PIMWriteReg || req_it->type_id == Request::Type::PIMBroadcastReg){
            s_databus_leisure_cycle += m_clk - m_databus_last_leisure_cycle;
            m_databus_last_leisure_cycle = m_clk + m_dram->m_timing_vals("nBL64");
            s_last_access_cycle = m_clk;
          }

          if (req_it->type_id == Request::Type::Read) {
            req_it->depart = m_clk + m_dram->m_read_latency + m_additional_read_latency;
            // if (req_it->depart - req_it->arrive > 500){
            //   if (m_channel_id == 0){
            //     //printf("long cpu request!\n");
            //   }
            // }
            pending.push_back(*req_it);
          } else if (req_it->type_id == Request::Type::Write) {
            // TODO: Add code to update statistics
          }
          //bool flag = 1;
          //if (m_channel_id == 0 && m_dram->vec2bankid(req_it->addr_vec) == 0) {
          //if (m_channel_id == 0){
            //printf("\tis issued, remove from buffer, pointer 0x%x, buffer_pointer 0x%p, size %d\n", req_it, buffer, buffer->size());
            //flag = 0;
          //}
          buffer->remove(req_it);
          //if (flag == 0) {
          //if (m_channel_id == 0){
            //printf("\tsize %d\n", buffer->size());
          //}
        } else {
          if (m_dram->m_command_meta(req_it->command).is_opening && req_it->type_id < Request::Type::CPURequest) {
            if (m_active_buffer.enqueue(*req_it)) {
              buffer->remove(req_it);
            }
          }
        }

      }
      else{
        // try to issue pim task
      }

    };


  private:
    /**
     * @brief    Helper function to check if a request is hitting an open row
     * @details
     * 
     */
    bool is_row_hit(ReqBuffer::iterator& req)
    {
        return m_dram->check_rowbuffer_hit(req->final_command, req->addr_vec);
    }
    /**
     * @brief    Helper function to check if a request is opening a row
     * @details
     * 
    */
    bool is_row_open(ReqBuffer::iterator& req)
    {
        return m_dram->check_node_open(req->final_command, req->addr_vec);
    }

    /**
     * @brief    
     * @details
     * 
     */
    void update_request_stats(ReqBuffer::iterator& req)
    {
      req->is_stat_updated = true;

      if (req->type_id == Request::Type::Read) 
      {
        if (is_row_hit(req)) {
          s_read_row_hits++;
          s_row_hits++;
          if (req->source_id != -1)
            s_read_row_hits_per_core[req->source_id]++;
        } else if (is_row_open(req)) {
          s_read_row_conflicts++;
          s_row_conflicts++;
          if (req->source_id != -1)
            s_read_row_conflicts_per_core[req->source_id]++;
        } else {
          s_read_row_misses++;
          s_row_misses++;
          if (req->source_id != -1)
            s_read_row_misses_per_core[req->source_id]++;
        } 
      } 
      else if (req->type_id == Request::Type::Write) 
      {
        if (is_row_hit(req)) {
          s_write_row_hits++;
          s_row_hits++;
        } else if (is_row_open(req)) {
          s_write_row_conflicts++;
          s_row_conflicts++;
        } else {
          s_write_row_misses++;
          s_row_misses++;
        }
      }
    }

    /**
     * @brief    Helper function to serve the completed read requests
     * @details
     * This function is called at the beginning of the tick() function.
     * It checks the pending queue to see if the top request has received data from DRAM.
     * If so, it finishes this request by calling its callback and poping it from the pending queue.
     */
    void serve_completed_reads() {
      if (pending.size()) {
        //printf("[MC %d] Serving completed reads, pending size %d\n", m_clk, pending.size());
        // Check the first pending request
        auto& req = pending[0];
        if (req.depart <= m_clk) {
          // Request received data from dram
          //if (req.depart - req.arrive > 1) {
            // Check if this requests accesses the DRAM or is being forwarded.
            // TODO add the stats back
            //s_read_latency += req.depart - req.arrive;
            s_read_latency += m_clk - req.arrive;
           // s_read_latency += m_clk - req.depart;
          //}

          if (req.callback) {
            // If the request comes from outside (e.g., processor), call its callback
            req.callback(req);
          }
          // Finally, remove this request from the pending queue
          pending.pop_front();
        }
      };
    };


    /**
     * @brief    Checks if we need to switch to write mode
     * 
     */
    void set_write_mode() {
      if (!m_is_write_mode) {
        if ((m_write_buffer.size() > m_wr_high_watermark * m_write_buffer.max_size) || m_read_buffer.size() == 0) {
          m_is_write_mode = true;
        }
      } else {
        if ((m_write_buffer.size() < m_wr_low_watermark * m_write_buffer.max_size) && m_read_buffer.size() != 0) {
          m_is_write_mode = false;
        }
      }
    };


    /**
     * @brief    Helper function to find a request to schedule from the buffers.
     * 
     */
    bool schedule_request(ReqBuffer::iterator& req_it, ReqBuffer*& req_buffer) {
      bool request_found = false;
      bool act_request_found = false;
      // 2.1    First, check the act buffer to serve requests that are already activating (avoid useless ACTs)
      if (req_it= m_scheduler->get_best_request(m_active_buffer); req_it != m_active_buffer.end()) {
        if (m_dram->check_ready(req_it->command, req_it->addr_vec)) {
            // request_found = true;
            act_request_found = true;
            req_buffer = &m_active_buffer;
        }
      }

      // 2.2    If no requests can be scheduled from the act buffer, check the rest of the buffers
      // if (!request_found) {
      if (true) {
        // 2.2.1    We first check the priority buffer to prioritize e.g., maintenance requests
        if (!act_request_found){
        // if (true){
          if (m_priority_buffer.size() != 0) {
            req_buffer = &m_priority_buffer;
            req_it = m_priority_buffer.begin();
            req_it->command = m_dram->get_preq_command(req_it->final_command, req_it->addr_vec);
            
            request_found = m_dram->check_ready(req_it->command, req_it->addr_vec);
            if (!request_found & m_priority_buffer.size() != 0) {
              return false;
            }
          }
        }

        // 2.2.1    If no request to be scheduled in the priority buffer, check the read and write buffers.
        if (!request_found) {
          bool rw_request_found = false;
          // Query the write policy to decide which buffer to serve
          set_write_mode();
          auto& buffer = m_is_write_mode ? m_write_buffer : m_read_buffer;
          if (auto rw_req_it = m_scheduler->get_best_request(buffer); rw_req_it != buffer.end()) {
            //request_found = m_dram->check_ready(req_it->command, req_it->addr_vec);
            rw_request_found = m_dram->check_ready(rw_req_it->command, rw_req_it->addr_vec);
            // if (!act_request_found){
            //   request_found = rw_request_found;
            //   req_it = rw_req_it;
            //   req_buffer = &buffer;
            // }
            // else{
            //   request_found = act_request_found;
            // }
            // if (false){
            if (rw_request_found){
              // compare with act request
              if (act_request_found){
                auto act_req_it = req_it;
                auto act_req_buffer = req_buffer;
                // req_it = m_scheduler->compare_act_and_rw(act_req_it, rw_req_it);
                req_it = act_req_it;
                if (req_it == act_req_it){
                  req_buffer = act_req_buffer;
                }
                else{
                  req_buffer = &buffer;
                }
                request_found = true;
              }
              else{
                req_it = rw_req_it;
                request_found = rw_request_found;
                req_buffer = &buffer;
              }
            }
          }
          if (!rw_request_found) request_found = act_request_found;
        }
      }
      

      // 2.3 If we find a request to schedule, we need to check if it will close an opened row in the active buffer.
      if (request_found) {
        if (m_dram->m_command_meta(req_it->command).is_closing) {
          auto& rowgroup = req_it->addr_vec;
          for (auto _it = m_active_buffer.begin(); _it != m_active_buffer.end(); _it++) {
            if (_it->type_id > Request::Type::CPURequest){
              continue;
            }
            auto& _it_rowgroup = _it->addr_vec;
            bool is_matching = true;
            for (int i = 0; i < m_bank_addr_idx + 1 ; i++) {
              if (_it_rowgroup[i] != rowgroup[i] && _it_rowgroup[i] != -1 && rowgroup[i] != -1) {
                is_matching = false;
                break;
              }
            }
            if (is_matching) {
              request_found = false;
              break;
            }
          }
        }
      }

      return request_found;
    }

    void finalize() override {
      s_avg_read_latency = (float) s_read_latency / (float) s_num_read_reqs;

      s_queue_len_avg = (float) s_queue_len / (float) (m_clk - s_last_clear_stats_cycle);
      s_read_queue_len_avg = (float) s_read_queue_len / (float) (m_clk - s_last_clear_stats_cycle);
      s_write_queue_len_avg = (float) s_write_queue_len / (float) (m_clk - s_last_clear_stats_cycle);
      s_priority_queue_len_avg = (float) s_priority_queue_len / (float) (m_clk - s_last_clear_stats_cycle);
      s_databus_leisure_cycle += m_clk - m_databus_last_leisure_cycle;

      return;
    }

    bool busy() override
    {
      for (auto plugin : m_plugins) {
        if (plugin->busy()) {
          return true;
        }
      }
      if (m_dram->busy()) return true;
      return false;
      //return m_read_buffer.size() > 0 || m_write_buffer.size() > 0 || m_priority_buffer.size() > 0 || pending.size() > 0;
    }
    void clear_stats() override{
      s_databus_leisure_cycle = 0;
      s_write_queue_hit = 0;
      s_read_latency = 0;
      s_num_read_reqs = 0;
      s_queue_len = 0;
      s_read_queue_len = 0;
      s_write_queue_len = 0;
      s_priority_queue_len = 0;
      s_num_other_reqs = 0;
      s_num_write_reqs = 0;
      s_row_hits = 0;
      s_row_misses = 0;
      for (size_t core_id = 0; core_id < m_num_cores; core_id++) {
        s_read_row_hits_per_core[core_id] = 0;
        s_read_row_misses_per_core[core_id] = 0;
        s_read_row_conflicts_per_core[core_id] = 0;
      }
      s_read_row_hits = 0;
      s_last_clear_stats_cycle = m_clk;
      s_cmd_issue_cycle = 0;
      s_leisure_cycle = 0;
      s_read_row_conflicts = 0;
      s_write_row_misses = 0;
      s_write_row_conflicts = 0;
      s_write_row_hits = 0;
    }

};
  
}   // namespace Ramulator
