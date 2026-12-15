// Custom RISC-V Tensix 2D-Torus Hardware Multicast Receiver Kernel
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t sem_id = get_arg_val<uint32_t>(0);
    const uint32_t iters  = get_arg_val<uint32_t>(1);
    const uint32_t sem_addr = get_semaphore(sem_id);
    volatile tt_l1_ptr uint32_t* local_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);

    for (uint32_t it = 1; it <= iters; ++it) {
        noc_semaphore_wait(local_sem, it);
    }
}
