#ifndef RAMULATOR_CONTROLLER_PLUGIN_PIMTASKMANAGERSINGLE_BANK_H
#define RAMULATOR_CONTROLLER_PLUGIN_PIMTASKMANAGERSINGLE_BANK_H
#include "base/type.h"
#include <vector>
#include <stdexcept>

namespace Ramulator{
    class PIMTaskManagerSingleBank final{
    public:
        int m_channel_id;
        int m_bank_num;
        Clk_t m_row_open_cycle;
        int m_pim_data_width;
        int m_row_len;
        int m_cycle_for_a_row;

        // task attribute:
        std::vector<int64_t> m_data_in_byte;
        std::vector<int64_t> m_data_left;
        std::vector<Clk_t> m_task_start_cycle;

        PIMTaskManagerSingleBank(){}

        void setup(const int & bank_num, const Clk_t &row_open_cycle, const int& pim_data_width, const int& row_len){
            m_bank_num = bank_num;
            m_row_open_cycle = row_open_cycle;
            m_pim_data_width = pim_data_width;
            m_row_len = row_len;
            m_cycle_for_a_row = m_row_open_cycle + (m_row_len * 8 / m_pim_data_width); 
            //init task attribute
            m_data_in_byte.resize(m_bank_num, -1);
            m_data_left.resize(m_bank_num, -1);
            m_task_start_cycle.resize(m_bank_num, -1);
        }

        bool NewTask(const int &bank_idx, const uint64_t & data_in_byte){
            if (m_data_left[bank_idx] > 0){
                return false;
            }
            //printf("\tnew task to bank %d!\n");
            m_data_in_byte[bank_idx] = data_in_byte;
            m_data_left[bank_idx] = data_in_byte;
            m_task_start_cycle[bank_idx] = -1;
            return true;
        }

        bool check_bank_finished(const int &bank_idx){
            return m_data_left[bank_idx] <= 0;
        }

        bool poll(const int &bank_idx, const Clk_t &cycle){
            // if (m_task_start_cycle[bank_idx] == -1){
            if(isVoid(bank_idx)){
                return true;
            }
            //if (m_task_start_cycle[bank_idx] == -1) return false;
            Clk_t task_len = cycle - m_task_start_cycle[bank_idx];
            if (m_task_start_cycle[bank_idx] == -1) task_len = 0;
            int data_processed = task_len / m_cycle_for_a_row * m_row_len;
            task_len %= m_cycle_for_a_row;
            data_processed += task_len * m_pim_data_width / 8;
            if (m_data_left[bank_idx] - data_processed <= 0){
                if (m_channel_id == 0){
                    printf("\t[%d] [ptm] task finished, bank %d, data left %d, started at %d\n", cycle, bank_idx, m_data_left[bank_idx], m_task_start_cycle[bank_idx]);
                }
                m_data_left[bank_idx] = -1;
                m_task_start_cycle[bank_idx] = -1;
                return true;
            }
            return false;
        }

        bool TaskStart(const int &bank_idx, const Clk_t& st){
            if (AlreadyStarted(bank_idx)){
                throw std::runtime_error("[pim task manager sb] Task already started");
                exit(1);
            }
            if (check_bank_finished(bank_idx)){
                return false;
            }
            m_task_start_cycle[bank_idx] = st;
            // printf("\t[%d] [ptm] task started, bank %d, data left %d, started at %d\n", st, bank_idx, m_data_left[bank_idx], m_task_start_cycle[bank_idx]);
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

        bool CheckTaskEnd(const int& bank_idx){
            return m_data_left[bank_idx] <= 0 && m_data_in_byte[bank_idx] > 0;
        }

        bool AlreadyStarted(const int& bank_idx){
            return m_task_start_cycle[bank_idx] > 0;
        }

        void Reset(const int& bank_idx){
            m_data_left[bank_idx] = -1;
            m_data_in_byte[bank_idx] = -1;
            m_task_start_cycle[bank_idx] = -1;
        }
        void ResetAll(){
            for (int i = 0; i < m_bank_num; i++){
                Reset(i);
            }
        }

        bool isVoid(const int& bank_idx){
            return m_data_in_byte[bank_idx] == -1;
        }

        bool isAllVoid(){
            return std::all_of(m_data_in_byte.begin(), m_data_in_byte.end(), [](int64_t x){return x == -1;});
            // for (int i = 0; i < m_bank_num; i++){
            //     if (!isVoid(i)){
            //         printf("%d %d\n", i, m_data_in_byte[i]);
            //         return false;
            //     }
            // }
            // return true;
        }




    };
}

#endif