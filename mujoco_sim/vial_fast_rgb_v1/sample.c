// Expose the station's native per-tick contact reader independently of stepping.
#include "native.c"

int sample_contacts(const mjModel* m, mjData* d, int target, const int* role, double* state) {
    double row[FIELDS];
    row[FLOOR_ID] = state[2];
    row[FLOOR_N] = state[3];
    row[WORST] = state[5];
    int code = contacts(m, d, target, role, row);
    if (code != OK) return code;
    state[0] = row[LEFT];
    state[1] = row[RIGHT];
    state[2] = row[FLOOR_ID];
    state[3] = row[FLOOR_N];
    state[4] = row[TOUCH];
    state[5] = row[WORST];
    return OK;
}
