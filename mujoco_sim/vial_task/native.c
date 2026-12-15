// Native policy stepping for independent M2 worlds sharing one immutable model.
#include <mujoco/mujoco.h>
#include <math.h>
#include <string.h>

_Static_assert(sizeof(mjtNum) == sizeof(double), "Use the double-precision MuJoCo wheel");

// These roles and output columns are assigned in vector.py.
enum Role { PASSIVE, ROBOT, FINGER, LEFT_PAD, RIGHT_PAD, FLOOR_A, FLOOR_B };
enum Failure { OK, SOLVER_WARNING, ROBOT_CONTACT, UNEXPECTED_GRIP, PENETRATION, NEIGHBOR };
enum Field {
    WIDTH = 12, LEFT, RIGHT, MIN_LEFT, MIN_RIGHT, FLOOR_ID, FLOOR_N, TOUCH,
    BOTTOM, AXIS = BOTTOM+3, TIME = AXIS+3, FAILURE, WORST, SOURCE, GOAL = SOURCE+3, UP = GOAL+3, ASLEEP = UP+3, FIELDS
};

static int contacts(const mjModel* m, mjData* d, int target, const int* role, double* row) {
    for (int i=0; i<mjNWARNING; ++i) {
        if (d->warning[i].number) return SOLVER_WARNING;
    }
    row[LEFT] = row[RIGHT] = row[TOUCH] = 0;
    int refreshed = d->body_awake[target] == mjS_AWAKE;
    if (refreshed) row[FLOOR_N] = row[FLOOR_ID] = 0;
    for (int i=0; i<d->ncon; ++i) {
        const mjContact* c = d->contact + i;
        int a = c->geom[0], b = c->geom[1];
        if (m->geom_bodyid[a] != target && m->geom_bodyid[b] != target) {
            if ((role[a] >= ROBOT && role[a] <= RIGHT_PAD) ||
                (role[b] >= ROBOT && role[b] <= RIGHT_PAD)) return ROBOT_CONTACT;
            continue;
        }
        if (!refreshed) {
            row[FLOOR_N] = row[FLOOR_ID] = 0;
            refreshed = 1;
        }
        int other = m->geom_bodyid[a] == target ? b : a;
        int type = role[other];
        mjtNum force[6];
        if (type >= FINGER && type <= RIGHT_PAD) {
            row[TOUCH] = 1;
            if (type != FINGER) {
                mj_contactForce(m, d, i, force);
                row[type == LEFT_PAD ? LEFT : RIGHT] += force[0];
            }
            continue;
        }
        if (type == ROBOT) return UNEXPECTED_GRIP;
        row[WORST] = fmin(row[WORST], c->dist);
        if (c->dist < 0) return PENETRATION;
        if (m->geom_bodyid[other] > target) return NEIGHBOR;
        if (type == FLOOR_A || type == FLOOR_B) {
            mj_contactForce(m, d, i, force);
            if (force[0] > 0) {
                row[FLOOR_ID] = type == FLOOR_A ? 1 : 2;
                row[FLOOR_N] += force[0];
            }
        }
    }
    return OK;
}

static void advance(const mjModel* m, mjData* d, int target, const int* role,
                    const double* input, int steps, double* row) {
    if (steps && row[FAILURE]) return;  // Failed lanes latch until reset.
    if (steps <= 0) {
        if (steps == 0) {
            memset(row, 0, FIELDS*sizeof(double));
            mj_resetDataKeyframe(m, d, 0);
            mju_copy(d->qpos, input, m->nq);
            mju_copy(d->ctrl, input, 8);
        }
        mj_forward(m, d);
        row[FAILURE] = contacts(m, d, target, role, row);
        row[MIN_LEFT] = row[LEFT];
        row[MIN_RIGHT] = row[RIGHT];
    } else {
        double start[8], delta[8];
        mju_copy(start, d->ctrl, 8);
        for (int k=0; k<6; ++k) delta[k] = input[k] - start[k];
        delta[6] = input[6]/2 - start[6];
        delta[7] = -input[6]/2 - start[7];
        row[MIN_LEFT] = row[MIN_RIGHT] = INFINITY;
        for (int t=1; t<=steps; ++t) {
            double u = (double)t / steps;
            for (int k=0; k<8; ++k) d->ctrl[k] = start[k] + delta[k]*u;
            mj_step(m, d);
            row[FAILURE] = contacts(m, d, target, role, row);
            row[MIN_LEFT] = fmin(row[MIN_LEFT], row[LEFT]);
            row[MIN_RIGHT] = fmin(row[MIN_RIGHT], row[RIGHT]);
            if (row[FAILURE]) break;
        }
    }
    mju_copy(row, d->qpos, 6);
    mju_copy(row+6, d->qvel, 6);
    row[WIDTH] = d->qpos[6] - d->qpos[7];
    mju_copy3(row+BOTTOM, d->xpos + 3*target);
    for (int k=0; k<3; ++k) row[AXIS+k] = d->xmat[9*target + 3*k+2];
    row[TIME] = d->time;
    row[ASLEEP] = d->body_awake[target] == mjS_ASLEEP;
}

int vial_fields(void) { return FIELDS; }

void vial_step(const mjModel* m, mjData* const* data, int target, const int* role,
               int count, const int* ids, int threads, const double* inputs,
               int steps, const int* boxes, const double* slots, double* rows) {
    // A step uses 7 targets. Reset uses the full keyframe-derived configuration.
    int stride = steps < 0 ? 0 : (steps ? 7 : m->nq);
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1) if(threads>1)
    for (int i=0; i<count; ++i) {
        int id = ids[i];
        mjData* d = data[id];
        double* row = rows + id*FIELDS;
        advance(m, d, target, role, inputs+i*stride, steps, row);
        for (int k=0; k<2; ++k) {
            int box = boxes[2*id+k];
            double offset[3];
            double* local = row + (k ? GOAL : SOURCE);
            mju_sub3(offset, row+BOTTOM, d->xpos + 3*box);
            mju_mulMatTVec3(local, d->xmat + 9*box, offset);
            mju_subFrom3(local, slots + 6*id + 3*k);
            if (k) mju_mulMatTVec3(row+UP, d->xmat + 9*box, row+AXIS);
        }
    }
}
