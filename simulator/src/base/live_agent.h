#ifndef     RAMULATOR_BASE_LIVE_AGENT_H
#define     RAMULATOR_BASE_LIVE_AGENT_H

// Live runs: a program outside the simulator (POLARIS or a policy it is compared with) picks the setting of every PIM
// kernel. When a kernel has finished in every bank, the simulator writes one line to the pipe `agent_to`,
//   <launch> <start> <end>, then for each core <instructions at start> <instructions at end> <stall> <wait> <PIM wait>
// and reads the setting of the next kernel from the pipe `agent_from`,
//   <pred_th> <bus_th> <io_send_interval> <idle_threshold> <nPTL>
// Its first line is "start". Start and end are CPU cycles. The other counters cover the time in between: CPU cycles in
// which the core's oldest instruction waited for memory, DRAM cycles in which the core's oldest read waited in a memory
// controller (summed over the channels), and those of them in which PIM held it back. The last two need the controller
// option asm_counters.

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace Ramulator {

class LiveAgent {
  public:
    static constexpr int MAX_CORES = 4, MAX_CHANNELS = 16;
    struct Setting { int pred_th = 16, bus_th = 12; long io_send_interval = 480, idle_threshold = 0; int nPTL = 0; };
    struct Counters { long insts = 0; double stall = 0, wait = 0, pim_wait = 0; };

    static LiveAgent& get() { static LiveAgent agent; return agent; }

    bool enabled = false;
    Setting setting;
    long version = 0;                         // changes with every setting read, so that each arbiter applies it once
    long start_delay = 0;                     // CPU cycle before which the first kernel does not start
    long pim_pending[MAX_CHANNELS] = {};      // PIM requests queued or running in each channel, counted by its arbiter
    double read_wait[MAX_CORES][2] = {};      // per core: DRAM cycles its oldest read waited, and waited behind PIM
    std::function<std::vector<Counters>()> counters;

    bool drained() const {
      for (long n : pim_pending) if (n) return false;
      return true;
    }

    void connect(const std::string& to, const std::string& from, long delay) {
      m_to = std::fopen(to.c_str(), "w");
      m_from = std::fopen(from.c_str(), "r");
      if (!m_to || !m_from) throw std::runtime_error("Live agent: cannot open the pipes " + to + " and " + from);
      start_delay = delay;
      enabled = true;
    }

    // Reports the launch that has just finished and reads the setting of the next one. Returns its nPTL, or -1 at the end.
    int next(long launch, long clk, bool more) {
      const auto now = counters();
      if (launch == 0) std::fprintf(m_to, "start");
      else {
        std::fprintf(m_to, "%ld %ld %ld", launch - 1, m_start, clk);
        for (size_t i = 0; i < now.size(); i++)
          std::fprintf(m_to, " %ld %ld %.0f %.0f %.0f", m_before[i].insts, now[i].insts, now[i].stall - m_before[i].stall,
                       now[i].wait - m_before[i].wait, now[i].pim_wait - m_before[i].pim_wait);
      }
      std::fprintf(m_to, "\n");
      std::fflush(m_to);
      if (!more) return -1;
      Setting s;
      if (std::fscanf(m_from, "%d %d %ld %ld %d", &s.pred_th, &s.bus_th, &s.io_send_interval, &s.idle_threshold, &s.nPTL) != 5 || s.nPTL <= 0) return -1;
      setting = s;
      version++;
      m_start = clk;
      m_before = now;
      return s.nPTL;
    }

  private:
    FILE *m_to = nullptr, *m_from = nullptr;
    long m_start = 0;
    std::vector<Counters> m_before;
};

}        // namespace Ramulator

#endif   // RAMULATOR_BASE_LIVE_AGENT_H
