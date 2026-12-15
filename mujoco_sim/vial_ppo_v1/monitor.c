// Share the exact native contact reader and its role and failure enums.
#include "../vial_task/native.c"

enum Tick { TIME_S, LEFT_N, RIGHT_N, SUPPORT_N, GAP, BASE, CAP=BASE+3,
            NEIGHBOR_M=CAP+3, SIDE, PEAK_N, DIST, FAULT, TICK_SIZE };
enum Judge { STREAK, LOCK, HOLD, DRIFT, TICKS, HIT, SUCCESS, FIRST, HOLD_AT, JUDGE_SIZE };
enum Fault { INVENTORY=6, LOST, BELOW, SLIP, UNSUPPORTED };
int tick_fields(void) {return TICK_SIZE;}
int judge_fields(void) {return JUDGE_SIZE;}

// Rack-local positions include all 198 other free vials. No sampling by distance.
static int inventory(const mjData* d, int target, const double *stock, double *out) {
    for (int i=1;i<199;i++,stock+=5) {
        int box=(int)stock[0], vial=target+i;
        if (!d->body_awake[box] && !d->body_awake[vial]) continue;
        double p[3], local[3];
        mju_sub3(p,d->xpos+3*vial,d->xpos+3*box);
        mju_mulMatTVec3(local,d->xmat+9*box,p);
        *out=fmax(*out,mju_dist3(local,stock+1));
        if (local[2]>=stock[4]) return INVENTORY;
    }
    return OK;
}

static void sides(const mjModel* m,const mjData* d,int target,const int* role,
                  const int* kinds,double* r) {
    int mask=0;
    for (int i=0;i<d->ncon;i++) {
        const mjContact* c=d->contact+i;
        int a=c->geom[0], b=c->geom[1];
        int ta=m->geom_bodyid[a]==target, tb=m->geom_bodyid[b]==target;
        int ra=role[a]>=ROBOT && role[a]<=RIGHT_PAD, rb=role[b]>=ROBOT && role[b]<=RIGHT_PAD;
        if (!(ta||tb||ra||rb)) continue;
        int other=ta?b:tb?a:ra?b:a;
        if ((ta||tb) && (role[other]==LEFT_PAD || role[other]==RIGHT_PAD ||
            (role[other]>=FLOOR_A && c->dist>=0))) continue;
        mask|=kinds[other];
        double f[6]={0};
        if (c->efc_address>=0) mj_contactForce(m,d,i,f);
        r[PEAK_N]=fmax(r[PEAK_N],f[0]);
        r[DIST]=fmin(r[DIST],c->dist);
    }
    r[SIDE]=mask;
}

static int retain(const mjData* d, const int* ids, const double* cfg, double* all,
                  double* r, double* j, int hold_request) {
    int target=ids[0], box=ids[1];
    double middle[3], base[3], axis[3], local[3];
    mju_sub3(base,d->xpos+3*target,d->xpos+3*box);
    mju_mulMatTVec3(local,d->xmat+9*box,base);
    r[GAP]=local[2]-cfg[0];
    for (int k=0;k<3;k++) {
        middle[k]=(d->xpos[3*ids[2]+k]+d->xpos[3*ids[3]+k])*.5;
        axis[k]=d->xmat[9*target+3*k+2];
    }
    mju_sub3(base,d->xpos+3*target,middle);
    mju_mulMatTVec3(r+BASE,d->xmat+9*ids[2],base);
    mju_addToScl3(base,axis,cfg[1]);
    mju_mulMatTVec3(r+CAP,d->xmat+9*ids[2],base);
    int good=fmin(r[LEFT_N],r[RIGHT_N])>=cfg[2];
    j[STREAK]=good?j[STREAK]+1:0;
    if (!j[LOCK] && (j[STREAK]>=24 || r[SUPPORT_N]<=0)) {
        if (!good) return UNSUPPORTED;
        j[LOCK]=1;
        j[FIRST]=j[TICKS]-j[STREAK];
    }
    if (!j[LOCK]) return OK;
    if (!good) return LOST;
    if (hold_request && !j[HOLD]) j[HOLD_AT]=j[TICKS]-1;
    if (hold_request || j[HOLD]) {
        if (r[GAP]<=0) return BELOW;
        double* ref=all+(int)j[HOLD_AT]*TICK_SIZE;
        // Match Checks.retained: compare the entire prior lift with first hold.
        for (double* q=j[HOLD]?r:all+(int)j[FIRST]*TICK_SIZE;q<=r;q+=TICK_SIZE) {
            j[DRIFT]=fmax(j[DRIFT],fmax(mju_dist3(q+BASE,ref+BASE),mju_dist3(q+CAP,ref+CAP)));
        }
        if (j[DRIFT]>cfg[3]) return SLIP;
        if (++j[HOLD]>=360) j[SUCCESS]=1;
    }
    return OK;
}

void pick_step(const mjModel* m, mjData* const* data, int n, const int* ids,
               const int* role, const int* kinds, const double* cfg, const double* stock,
               const double* commands, const int* hold, int capacity, double* rows,
               double* traces, double* judge) {
    #pragma omp parallel for num_threads(n) schedule(static) if(n>1)
    for (int lane=0;lane<n;lane++) {
        mjData* d=data[lane];
        double *j=judge+lane*JUDGE_SIZE, *row=rows+lane*FIELDS;
        double *all=traces+lane*capacity*TICK_SIZE;
        for (int k=0;k<4 && !j[HIT] && !j[SUCCESS];k++) {
            const double* u=commands+(4*lane+k)*7;
            double start[8], delta[8];
            mju_copy(start,d->ctrl,8);
            for (int a=0;a<6;a++) delta[a]=u[a]-start[a];
            delta[6]=u[6]*.5-start[6];
            delta[7]=-u[6]*.5-start[7];
            for (int t=1;t<=6;t++) {
                for (int a=0;a<8;a++) d->ctrl[a]=start[a]+delta[a]*(t/6.);
                mj_step(m,d);
                double *r=all+(int)j[TICKS]*TICK_SIZE;
                j[TICKS]++;
                mju_zero(r,TICK_SIZE);
                int fault=contacts(m,d,ids[0],role,row);
                sides(m,d,ids[0],role,kinds,r);
                r[TIME_S]=d->time-1./720.;
                r[LEFT_N]=row[LEFT]; r[RIGHT_N]=row[RIGHT]; r[SUPPORT_N]=row[FLOOR_N];
                if (!fault) fault=inventory(d,ids[0],stock,r+NEIGHBOR_M);
                if (!fault) fault=retain(d,ids,cfg,all,r,j,hold[lane]);
                r[FAULT]=j[HIT]=fault;
                if (fault || j[SUCCESS]) break;
            }
        }
    }
}
