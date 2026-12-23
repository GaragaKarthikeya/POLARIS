#ifndef RAMULATOR_CONTROLLER_PLUGIN_PIMTASKMANAGER_H
#define RAMULATOR_CONTROLLER_PLUGIN_PIMTASKMANAGER_H
#include "base/type.h"
#include <vector>

namespace Ramulator{
    class PIMTaskManager final{
    public:
        int m_channel_id;
        int m_bank_num;
        Clk_t m_row_open_cycle;
        int m_pim_data_width;
        int m_row_len;
        int m_cycle_for_a_row;

        // task attribute:
        int64_t m_data_in_byte;
        std::vector<int64_t> m_data_left;
        std::vector<Clk_t> m_task_start_cycle;

        PIMTaskManager(){}

        void setup(const int & bank_num, const Clk_t &row_open_cycle, const int& pim_data_width, const int& row_len){
            m_bank_num = bank_num;
            m_row_open_cycle = row_open_cycle;
            m_pim_data_width = pim_data_width;
            m_row_len = row_len;
            m_cycle_for_a_row = m_row_open_cycle + (m_row_len * 8 / m_pim_data_width); 
            m_data_left.resize(0);
            m_task_start_cycle.resize(0);
        }

        bool NewTask(const uint64_t & data_in_byte){
            if (m_channel_id == 0)
            printf("[ptm] channel %d, new task, data_in_byte: %d\n", m_channel_id, data_in_byte);
            for (auto &dl: m_data_left){
                if (dl > 0){
                    return false;
                }
            }
            m_data_in_byte = data_in_byte;
            m_data_left = std::vector<int64_t>(m_bank_num, data_in_byte);
            m_task_start_cycle = std::vector<Clk_t>(m_bank_num, -1);
            return true;
        }

        bool check_bank_finished(const int &bank_idx){
            return m_data_left[bank_idx] <= 0;
        }

        bool poll(const int &bank_idx, const Clk_t &cycle){
            if (m_task_start_cycle[bank_idx] == -1){
                return true;
            }
            Clk_t task_len = cycle - m_task_start_cycle[bank_idx];
            int data_processed = task_len / m_cycle_for_a_row * m_row_len;
            task_len %= m_cycle_for_a_row;
            data_processed += task_len * m_pim_data_width / 8;
            if (m_data_left[bank_idx] - data_processed <= 0){
                m_data_left[bank_idx] = 0;
                m_task_start_cycle[bank_idx] = -1;
                // if (m_channel_id == 0){
                //     printf("[ptm] bank %d, task finished\n", bank_idx);
                // }
                return true;
            }
            else{
               // printf("\t bank %d, %d left, %d data_processed\n", bank_idx, m_data_left[bank_idx], data_processed);
            }
            return false;
        }

        bool TaskStart(const int &bank_idx, const Clk_t& st){
            if (m_channel_id == 0){
               // printf("[ptm] channel %d, set task start, bank %d, cycle %d\n", m_channel_id, bank_idx, st);
            }
            if (m_task_start_cycle[bank_idx] != -1){
                throw std::runtime_error("Task already started");
                exit(1);
            }
            if (check_bank_finished(bank_idx)){
                return false;
            }
            m_task_start_cycle[bank_idx] = st;
            return true;
        }

        bool TaskPause(const int &bank_idx, const Clk_t& cycle){
            if (m_channel_id == 0){
               // printf("[ptm] channel %d, set task pause, bank %d, cycle %d\n", m_channel_id, bank_idx, cycle);
            }

            if (m_task_start_cycle[bank_idx] == -1){
                throw std::runtime_error("Task already paused");
                exit(1);
            }
            if (cycle <= m_task_start_cycle[bank_idx]){
                return false;
            }
            Clk_t task_len = cycle - m_task_start_cycle[bank_idx];
            m_task_start_cycle[bank_idx] = -1;
            int data_processed = task_len / m_cycle_for_a_row * m_row_len;
            task_len %= m_cycle_for_a_row;
            data_processed += task_len * m_pim_data_width / 8;
            m_data_left[bank_idx] -= data_processed;
            if (m_data_left[bank_idx] <= 0){
                m_data_left[bank_idx] = 0;
            }
            return true;
        }

        bool CheckTaskEnd(){
            //printf("check end!\n");
            if (m_data_left.size() == 0){
                return false;
            }
            for (auto &dl: m_data_left){
                if (dl > 0){
                    return false;
                }
            }
            // printf("[ptm] find all finished!\n");
            return true;
        }

        void Reset(){
            m_data_in_byte = 0;
            m_data_left.resize(0);
            m_task_start_cycle.resize(0);
        }

        bool isVoid(){
            return m_data_left.size() == 0;
        }

        bool IsTaskRunning(const int &bank_idx, const Clk_t &cycle) const{
            return m_task_start_cycle[bank_idx] != -1;
        }




    };
}

#endif