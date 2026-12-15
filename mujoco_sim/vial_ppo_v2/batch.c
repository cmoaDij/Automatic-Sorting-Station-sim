// Each physical start has its own order, moving box, inventory and slot.
#include "../vial_ppo_v1/monitor.c"

void mixed_step(const mjModel* m, mjData* const* data, int n, const int* ids,
                const int* roles, const int* kinds, const double* cfg, const double* stock,
                const double* commands, const int* hold, int capacity, double* rows,
                double* traces, double* judge) {
    #pragma omp parallel for num_threads(n) schedule(static) if(n>1)
    for (int i=0;i<n;i++) {
        pick_step(m,data+i,1,ids+4*i,roles,kinds,cfg+4*i,stock+198*5*i,
                  commands+28*i,hold+i,capacity,rows+i*FIELDS,traces+i*capacity*TICK_SIZE,
                  judge+i*JUDGE_SIZE);
    }
}
