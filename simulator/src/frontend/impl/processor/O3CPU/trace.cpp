#include <filesystem>
#include <iostream>
#include <fstream>

#include <spdlog/spdlog.h>

#include "base/exception.h"
#include "base/utils.h"
#include "frontend/impl/processor/O3CPU/trace.h"


namespace Ramulator {

namespace fs = std::filesystem;

O3CPUTrace::O3CPUTrace(std::string file_path_str) {
  fs::path trace_path(file_path_str);
  if (!fs::exists(trace_path)) {
    throw ConfigurationError("Trace {} does not exist!", file_path_str);
  }

  std::ifstream trace_file(trace_path);
  if (!trace_file.is_open()) {
    throw ConfigurationError("Trace {} cannot be opened!", file_path_str);
  }

  std::string line;
  while (std::getline(trace_file, line)) {
    std::vector<std::string> tokens;
    tokenize(tokens, line, " ");

    int num_tokens = tokens.size();
    if (num_tokens != 3 & num_tokens != 4) {
      throw ConfigurationError("Trace {} format invalid!", file_path_str);
    }
    int thread_id = std::stoi(tokens[0]);
    int bubble_count = std::stoi(tokens[1]);
    Addr_t load_addr = std::stoll(tokens[2]);

    bool has_store = num_tokens == 3 ? false : true; 
    if (has_store) {
      Addr_t store_addr = std::stoll(tokens[3]);
      m_trace.push_back({bubble_count, load_addr, store_addr});
    } else {
      m_trace.push_back({bubble_count, load_addr, -1});
    }
  }

  trace_file.close();
  m_trace_length = m_trace.size();
}

}        // namespace Ramulator
