#include <algorithm>
#include <filesystem>
#include <iostream>
#include <fstream>

#include <spdlog/spdlog.h>

#include "base/exception.h"
#include "base/utils.h"
#include "frontend/impl/processor/Concurrent_CPUPIM/cpu_core.h"
#include "frontend/impl/processor/Concurrent_CPUPIM/llc.h"

namespace Ramulator
{

  namespace fs = std::filesystem;

  CCPCPUCore::Trace::Trace(std::string file_path_str)
  {
    fs::path trace_path(file_path_str);
    if (!fs::exists(trace_path))
    {
      throw ConfigurationError("Trace {} does not exist!", file_path_str);
    }

    std::ifstream trace_file(trace_path);
    if (!trace_file.is_open())
    {
      throw ConfigurationError("Trace {} cannot be opened!", file_path_str);
    }

    int row_index = 0;
    std::string line;
    while (std::getline(trace_file, line))
    {
      std::vector<std::string> tokens;
      tokenize(tokens, line, " ");

      int num_tokens = tokens.size();
      if (num_tokens != 3 & num_tokens != 4)
      {
        throw ConfigurationError("Trace {} format invalid! row: {}, line: {}", file_path_str, row_index, line);
      }
      row_index++;
      int bubble_count = 0;
      try{
        bubble_count = std::stoi(tokens[1]);
      }
      catch(const std::exception& e){
        bubble_count = 0;
      }
      Addr_t load_addr = 0;
      if (tokens[2][0] == '0' && tokens[2][1] == 'x') {
        try{
          load_addr = std::stoull(tokens[2].substr(2), nullptr, 16);
        }
        catch(const std::exception& e){
          //printf("[%d] %s\n", row_index, e.what());
          continue;
        }
      }
      else{
        load_addr = std::stoull(tokens[2]);
      }

      if (load_addr == 0) {
        load_addr = -1;
      }

      bool has_store = num_tokens == 3 ? false : true;
      if (has_store)
      {
        Addr_t store_addr;
        if (tokens[3][0] == '0' && tokens[3][1] == 'x') {
        try{
         store_addr = std::stoll(tokens[3].substr(2), nullptr, 16);
        }
        catch(const std::exception& e){
          //printf("[%d] %s\n", row_index, e.what());
          continue;
        }
        }
        else{
          store_addr = std::stoll(tokens[3]);
        }
        m_trace.push_back({bubble_count, load_addr, store_addr});
      }
      else
      {
        m_trace.push_back({bubble_count, load_addr, -1});
      }
      m_total_insts+= bubble_count + 1; 
    }
    printf("total insts: %ld\n", m_total_insts);
    printf("total trace: %ld\n", m_trace.size());

    trace_file.close();
    m_trace_length = m_trace.size();
  }

  const CCPCPUCore::Trace::Inst &CCPCPUCore::Trace::get_next_inst()
  {
    Inst &inst = m_trace[m_curr_trace_idx];
    m_curr_trace_idx = (m_curr_trace_idx + 1) % m_trace_length;
    // shift when loop
    if(inst.load_addr != -1){
      inst.load_addr += 4096;
    }
    if(inst.store_addr != -1){
      inst.store_addr += 4096;
    }
    return inst;
  }

  CCPCPUCore::InstWindow::InstWindow(int ipc, int depth) : m_ipc(ipc), m_depth(depth),
                                                          m_ready_list(depth, false), m_addr_list(depth, -1) {};

  bool CCPCPUCore::InstWindow::is_full()
  {
    return m_load == m_depth;
  }

  void CCPCPUCore::InstWindow::insert(bool ready, Addr_t addr)
  {
    m_ready_list.at(m_head_idx) = ready;
    m_addr_list.at(m_head_idx) = addr;

    m_head_idx = (m_head_idx + 1) % m_depth;
    m_load++;
  }

  int CCPCPUCore::InstWindow::retire()
  {
    if (m_load == 0)
      return 0;

    int num_retired = 0;
    while (m_load > 0 && num_retired < m_ipc)
    {
      if (!m_ready_list.at(m_tail_idx))
        break;

      m_tail_idx = (m_tail_idx + 1) % m_depth;
      m_load--;
      num_retired++;
    }
    return num_retired;
  }

  void CCPCPUCore::InstWindow::set_ready(Addr_t addr)
  {
    if (m_load == 0)
      return;

    int index = m_tail_idx;
    for (int i = 0; i < m_load; i++)
    {
      if (m_addr_list[index] == addr)
      {
        m_ready_list[index] = true;
      }
      index++;
      if (index == m_depth)
      {
        index = 0;
      }
    }
  }

  bool CCPCPUCore::InstWindow::is_empty()
  {
    return m_load == 0;
  }

  CCPCPUCore::CCPCPUCore(int id, int ipc, int depth, size_t num_expected_insts, int cpu_warmup_round, int max_warm_insts, std::string trace_path, ITranslation *translation, CCPLLC *llc) : m_id(id), m_window(ipc, depth), m_trace(trace_path), m_num_expected_insts(num_expected_insts), m_cpu_warmup_round(cpu_warmup_round), m_max_warm_insts(max_warm_insts), m_translation(translation), m_llc(llc), s_have_cleared(false)
  {
    // Fetch the instructions and addresses for tick 0
    auto inst = m_trace.get_next_inst();
    m_num_bubbles = inst.bubble_count;
    m_load_addr = inst.load_addr;
    m_writeback_addr = inst.store_addr;
  }

  void CCPCPUCore::load_schedule(const std::string& path)
  {
    // One line per visit: "<trace> <instructions>"
    std::ifstream file(path);
    if (!file.is_open()) throw ConfigurationError("Schedule {} cannot be opened!", path);
    std::vector<std::string> names;
    std::string line;
    while (std::getline(file, line))
    {
      std::vector<std::string> tokens;
      tokenize(tokens, line, " ");
      if (tokens.size() != 2) throw ConfigurationError("Schedule {}, invalid line: {}", path, line);
      int app = std::find(names.begin(), names.end(), tokens[0]) - names.begin();
      if (app == names.size())
      {
        names.push_back(tokens[0]);
        m_apps.push_back(Trace(tokens[0]));
      }
      m_visits.push_back({app, std::stol(tokens[1])});
    }
    if (m_visits.empty()) throw ConfigurationError("Schedule {} is empty!", path);
    m_visit = m_visits.size() - 1;   // fetch_next moves on to the first visit
    fetch_next();
  }

  void CCPCPUCore::fetch_next()
  {
    Addr_t offset = 0;
    if (!m_visits.empty())
    {
      if (m_visit_insts_left <= 0)
      {
        m_visit = (m_visit + 1) % m_visits.size();
        m_app = m_visits[m_visit].app;
        m_visit_insts_left = m_visits[m_visit].insts;
      }
      offset = (Addr_t)(m_app + 1) << 48;
    }
    auto inst = m_visits.empty() ? m_trace.get_next_inst() : m_apps[m_app].get_next_inst();
    m_visit_insts_left -= inst.bubble_count + 1;
    m_num_bubbles = inst.bubble_count;
    m_load_addr = inst.load_addr == -1 ? -1 : inst.load_addr + offset;
    m_load_addr -= m_load_addr % m_llc->m_linesize_bytes;
    m_writeback_addr = inst.store_addr == -1 ? -1 : inst.store_addr + offset;
    m_writeback_addr -= m_writeback_addr % m_llc->m_linesize_bytes;
  }

  void CCPCPUCore::tick()
  {
    m_clk++;
    if (m_num_expected_insts == 0){
      reached_expected_num_insts = true;
      return;
    }

   // if (is_finished())
    if (reached_expected_num_insts)
    {
      return;
    }

    int num_retired = m_window.retire();
    if (s_have_cleared && num_retired == 0 && m_window.is_head_blocked())
    {
      s_stall_cycles++;
    }
    s_insts_retired += num_retired;
    //if (num_retired > 0)
    //  printf("retired %d \n", s_insts_retired);
    if (s_have_cleared && !reached_expected_num_insts)
    {
      if (s_insts_retired >= m_num_expected_insts)
      {
        printf("core %d reached expected num insts\n", m_id);
        reached_expected_num_insts = true;
        s_cycles_recorded = m_clk;
      }
    }

    // First, issue the non-memory instructions
    int num_inserted_insts = 0;
    while (m_num_bubbles > 0)
    {
      if (num_inserted_insts == m_window.m_ipc)
      {
        return;
      }
      if (m_window.is_full())
      {
        return;
      };
      m_window.insert(true, -1);
      num_inserted_insts++;
      m_num_bubbles--;
    }

    // Second, try to send the load to the LLC
    if (m_load_addr != -1)
    {
      if (num_inserted_insts == m_window.m_ipc)
      {
        return;
      }
      if (m_window.is_full())
      {
        return;
      };

      Request load_request(m_load_addr, Request::Type::Read, m_id, m_callback);
      if (!m_translation->translate(load_request))
      {
        return;
      };

      if (m_llc->send(load_request))
      {
        m_window.insert(false, load_request.addr);
        m_load_addr = -1;
        if (m_writeback_addr != -1)
        {
          // If there is still writeback, return without getting the next trace line
          // The write back will be issued in the next cycle
          // TODO: Should we allow both load and writeback to issue at the same cycle?
          return;
        }
      }
      else
      {
        return;
      }
    }

    // Third, try to send the writeback to the LLC
    if (m_writeback_addr != -1)
    {
      Request writeback_request(m_writeback_addr, Request::Type::Write, m_id, m_callback);
      if (!m_translation->translate(writeback_request))
      {
        return;
      };
      if (!m_llc->send(writeback_request))
      {
        return;
      }
    }

    fetch_next();
  }

  void CCPCPUCore::receive(Request &req)
  {
    m_window.set_ready(req.addr);

    if (req.arrive != -1 && req.depart > m_last_mem_cycle)
    {
      if (!reached_expected_num_insts)
      {
        s_mem_access_cycles += (req.depart - std::max(m_last_mem_cycle, req.arrive));
        m_last_mem_cycle = req.depart;
      }
    }
  }


  // TODO: FIXME
  bool CCPCPUCore::is_finished()
  {
    return reached_expected_num_insts;// && m_window.is_empty();
  };

  void CCPCPUCore::finalize(){
    s_cycles_recorded = m_clk;
  }

} // namespace Ramulator
