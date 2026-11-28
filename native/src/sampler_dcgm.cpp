// DCGM fallback backend for GPUs where the CUPTI/PerfWorks periodic sampler is
// not supported (e.g. Volta/sm_70 datacenter GPUs such as the V100).
//
// NVIDIA's GPU metrics sampling (NVPW periodic sampler, used by Nsight Systems and
// by the primary path in sampler_engine.cpp) requires Turing (sm_75) or newer.
// DCGM's DCP profiling metrics (DCGM_FI_PROF_*) are a separate PerfWorks-based
// interface that supports datacenter GPUs starting with Volta. We dlopen
// libdcgm at runtime so the sampler keeps working on hosts without DCGM.
//
// Values are published on the same scale as the Nsight metrics (0..100 percent).
//
// Behaviour differences vs the PerfWorks (CUPTI periodic sampler) backend, which
// callers and the UI have to be aware of:
//
//  1. Metric coverage. Only 4 of the 9 default metrics exist in DCGM's profiling
//     fields: sm__pipe_tensor_cycles_active -> 1004, sm__pipe_fma_cycles_active ->
//     1007, sm__cycles_active -> 1002, dram__throughput -> 1005. The other ones
//     (pipe_alu, inst_executed_pipe_lsu, issue_active, l1tex wavefronts) stay NaN
//     forever, so Compute SOL becomes max(tensor, fp32) and Memory SOL becomes
//     dram only. DCGM has no FP64 mapping here either (field 1006 exists but is
//     deliberately not mapped, to keep Compute SOL semantics identical across
//     backends).
//  2. Sampling cadence. Volta..Ampere can watch one profiling metric group at a
//     time, so the worker rotates over the groups (see DcgmWorkerLoop). A single
//     metric therefore refreshes once per full pass (groups x (interval + 200 ms),
//     i.e. ~1.8 s for 4 groups at the default 250 ms interval), which is coarser
//     than the PerfWorks path's per-interval samples. Carry-forward publishing keeps
//     every derived value present in every record so the maxima never go blank.
//  3. Value definitions. DCGM ratio fields are fractions of elapsed time; they are
//     close to, but not bit-identical with, Nsight's pct_of_peak_sustained_elapsed.
//  4. Runtime dependencies and privileges. Needs libdcgm.so.3 plus its profiling
//     module (resolved by absolute path), and root or CAP_SYS_ADMIN. DCGM profiling
//     takes the perfmon subsystem exclusively, so it conflicts with Nsight tools
//     running on the same GPU.
//  5. Hardware scope. DCGM profiling covers datacenter GPUs from Volta onwards;
//     consumer cards report DCGM_ST_PROFILING_NOT_SUPPORTED.
#include "sampler_internal.hpp"

#include "dcgm_agent.h"
#include "dcgm_errors.h"
#include "dcgm_fields.h"
#include "dcgm_structs.h"

#include <dlfcn.h>

namespace utlz_sampler_internal {

namespace {

// ---- DCGM function pointer types (resolved via dlsym) ----
using fn_dcgmInit_t = dcgmReturn_t (*)();
using fn_dcgmStartEmbedded_t = dcgmReturn_t (*)(dcgmOperationMode_t, dcgmHandle_t*);
using fn_dcgmStopEmbedded_t = dcgmReturn_t (*)(dcgmHandle_t);
using fn_dcgmGetAllDevices_t = dcgmReturn_t (*)(dcgmHandle_t, unsigned int*, int*);
using fn_dcgmGetDeviceAttributes_t = dcgmReturn_t (*)(dcgmHandle_t, unsigned int, dcgmDeviceAttributes_t*);
using fn_dcgmGroupCreate_t = dcgmReturn_t (*)(dcgmHandle_t, dcgmGroupType_t, const char*, dcgmGpuGrp_t*);
using fn_dcgmGroupAddEntity_t = dcgmReturn_t (*)(dcgmHandle_t, dcgmGpuGrp_t, dcgm_field_entity_group_t, dcgm_field_eid_t);
using fn_dcgmGroupDestroy_t = dcgmReturn_t (*)(dcgmHandle_t, dcgmGpuGrp_t);
using fn_dcgmFieldGroupCreate_t = dcgmReturn_t (*)(dcgmHandle_t, int, unsigned short*, const char*, dcgmFieldGrp_t*);
using fn_dcgmFieldGroupDestroy_t = dcgmReturn_t (*)(dcgmHandle_t, dcgmFieldGrp_t);
using fn_dcgmWatchFields_t = dcgmReturn_t (*)(dcgmHandle_t, dcgmGpuGrp_t, dcgmFieldGrp_t, long long, double, int);
using fn_dcgmUnwatchFields_t = dcgmReturn_t (*)(dcgmHandle_t, dcgmGpuGrp_t, dcgmFieldGrp_t);
using fn_dcgmGetLatestValuesForFields_t =
    dcgmReturn_t (*)(dcgmHandle_t, int, unsigned short*, unsigned int, dcgmFieldValue_v1*);
using fn_dcgmProfGetSupportedMetricGroups_t = dcgmReturn_t (*)(dcgmHandle_t, dcgmProfGetMetricGroups_t*);

struct DcgmFns {
    fn_dcgmInit_t init = nullptr;
    fn_dcgmStartEmbedded_t startEmbedded = nullptr;
    fn_dcgmStopEmbedded_t stopEmbedded = nullptr;
    fn_dcgmGetAllDevices_t getAllDevices = nullptr;
    fn_dcgmGetDeviceAttributes_t getDeviceAttributes = nullptr;
    fn_dcgmGroupCreate_t groupCreate = nullptr;
    fn_dcgmGroupAddEntity_t groupAddEntity = nullptr;
    fn_dcgmGroupDestroy_t groupDestroy = nullptr;
    fn_dcgmFieldGroupCreate_t fieldGroupCreate = nullptr;
    fn_dcgmFieldGroupDestroy_t fieldGroupDestroy = nullptr;
    fn_dcgmWatchFields_t watchFields = nullptr;
    fn_dcgmUnwatchFields_t unwatchFields = nullptr;
    fn_dcgmGetLatestValuesForFields_t getLatestValuesForFields = nullptr;
    fn_dcgmProfGetSupportedMetricGroups_t profGetSupportedMetricGroups = nullptr;

    template <typename T>
    bool Resolve(T& slot, const char* name, void* lib) {
        void* sym = dlsym(lib, name);
        if (!sym) return false;
        slot = reinterpret_cast<T>(sym);
        return true;
    }
};

// Process-wide DCGM library + handle (shared across per-device backends).
struct DcgmShared {
    DcgmFns fns;
    void* lib = nullptr;
    dcgmHandle_t handle = 0;
    bool embedded = false;
    int refCount = 0;
};

// Must stay in sync with the metric names requested by the Go side
// (internal/ffi/sampler/metrics.go).
const char* const kMetricSMPipeTensorCyclesActive =
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed";
const char* const kMetricSMPipeFmaCyclesActive =
    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed";
const char* const kMetricSMCyclesActive = "sm__cycles_active.avg.pct_of_peak_sustained_elapsed";
const char* const kMetricDramThroughput = "dram__throughput.avg.pct_of_peak_sustained_elapsed";

// utilyze Nsight metric name -> DCGM profiling field id (0 = no mapping)
int DcgmFieldIdForMetric(const std::string& metric) {
    if (metric == kMetricSMPipeTensorCyclesActive) return DCGM_FI_PROF_PIPE_TENSOR_ACTIVE;
    if (metric == kMetricSMPipeFmaCyclesActive) return DCGM_FI_PROF_PIPE_FP32_ACTIVE;
    if (metric == kMetricSMCyclesActive) return DCGM_FI_PROF_SM_ACTIVE;
    if (metric == kMetricDramThroughput) return DCGM_FI_PROF_DRAM_ACTIVE;
    return 0;
}

struct DcgmGroupPlan {
    dcgmGpuGrp_t gpuGroup = 0;
    dcgmFieldGrp_t fieldGroup = 0;
    std::vector<unsigned short> fieldIds;
    // (metric index in globalMetricNames, index into fieldIds) pairs this group publishes.
    std::vector<std::pair<int, int>> metricToField;
};

struct DcgmBackend {
    State* s = nullptr;
    DcgmShared* shared = nullptr;
    int entityId = -1;
    std::vector<DcgmGroupPlan> groups;
};

} // namespace

DcgmShared* AcquireDcgmShared(State* s);
void ReleaseDcgmShared(State* s, DcgmShared* shared);
void DcgmWorkerLoop(State* s);

// ---- process-wide library/handle management ----

static DcgmShared* g_shared = nullptr;
static std::mutex g_sharedMutex;

// Build the list of directories to probe for libdcgm.
//
// In glibc secure-execution mode (AT_SECURE, triggered when the executable
// carries file capabilities such as setcap cap_sys_admin), the dynamic linker
// ignores LD_LIBRARY_PATH for dlopen() and may even strip it from the
// environment. We therefore always dlopen full paths. LD_LIBRARY_PATH is
// consulted best-effort via getenv(); the reliable out-of-band mechanism is
// the UTLZ_DCGM_LIB variable (a custom name glibc does not treat specially).
static bool DirKnown(const std::vector<std::string>& dirs, const std::string& d) {
    return std::find(dirs.begin(), dirs.end(), d) != dirs.end();
}

static std::vector<std::string> DcgmLibDirs() {
    std::vector<std::string> dirs;
    if (const char* ldp = std::getenv("LD_LIBRARY_PATH")) {
        std::stringstream ss(ldp);
        std::string entry;
        while (std::getline(ss, entry, ':')) {
            if (!entry.empty() && !DirKnown(dirs, entry)) dirs.push_back(entry);
        }
    }
    const char* defaults[] = {
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
        "/usr/local/lib",
        "/usr/local/dcgm/lib",
    };
    for (const char* d : defaults) {
        if (!DirKnown(dirs, d)) dirs.push_back(d);
    }
    return dirs;
}

DcgmShared* AcquireDcgmShared(State* s) {
    std::lock_guard<std::mutex> lock(g_sharedMutex);
    if (g_shared) {
        g_shared->refCount++;
        return g_shared;
    }

    DcgmShared* shared = new DcgmShared();
    // Try an explicit path first (set by the Go side or the operator), then full
    // paths from LD_LIBRARY_PATH, then standard install locations, then the bare
    // name (works when not in glibc secure-execution mode). Note: DCGM's
    // profiling module is loaded relative to libdcgm's own directory ($ORIGIN),
    // so a full-path dlopen is fine.
    // DCGM 3.x ships libdcgm.so.3, DCGM 4.x ships libdcgm.so.4. Try the newest
    // soname first in each directory, then the unversioned name, then the bare
    // names via the ld.so cache.
    static const char* kDcgmLibNames[] = {"libdcgm.so.4", "libdcgm.so.3", "libdcgm.so"};
    std::vector<std::string> candidates;
    if (const char* explicitPath = std::getenv("UTLZ_DCGM_LIB")) {
        if (*explicitPath) candidates.push_back(explicitPath);
    }
    for (const auto& d : DcgmLibDirs()) {
        for (const char* name : kDcgmLibNames) {
            candidates.push_back(d + "/" + name);
        }
    }
    for (const char* name : kDcgmLibNames) {
        candidates.push_back(name);
    }
    std::string lastErr;
    for (const auto& c : candidates) {
        shared->lib = dlopen(c.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (shared->lib) break;
        const char* err = dlerror();
        if (err) lastErr = err;
    }
    if (!shared->lib) {
        SetError(s, "DCGM fallback: could not dlopen libdcgm (" + lastErr +
                   "); install 'datacenter-gpu-manager' or set LD_LIBRARY_PATH");
        delete shared;
        return nullptr;
    }

    DcgmFns& f = shared->fns;
    bool ok = true;
    ok = f.Resolve(f.init, "dcgmInit", shared->lib) && ok;
    ok = f.Resolve(f.startEmbedded, "dcgmStartEmbedded", shared->lib) && ok;
    ok = f.Resolve(f.stopEmbedded, "dcgmStopEmbedded", shared->lib) && ok;
    ok = f.Resolve(f.getAllDevices, "dcgmGetAllDevices", shared->lib) && ok;
    ok = f.Resolve(f.getDeviceAttributes, "dcgmGetDeviceAttributes", shared->lib) && ok;
    ok = f.Resolve(f.groupCreate, "dcgmGroupCreate", shared->lib) && ok;
    ok = f.Resolve(f.groupAddEntity, "dcgmGroupAddEntity", shared->lib) && ok;
    ok = f.Resolve(f.groupDestroy, "dcgmGroupDestroy", shared->lib) && ok;
    ok = f.Resolve(f.fieldGroupCreate, "dcgmFieldGroupCreate", shared->lib) && ok;
    ok = f.Resolve(f.fieldGroupDestroy, "dcgmFieldGroupDestroy", shared->lib) && ok;
    ok = f.Resolve(f.watchFields, "dcgmWatchFields", shared->lib) && ok;
    ok = f.Resolve(f.unwatchFields, "dcgmUnwatchFields", shared->lib) && ok;
    ok = f.Resolve(f.getLatestValuesForFields, "dcgmGetLatestValuesForFields", shared->lib) && ok;
    ok = f.Resolve(f.profGetSupportedMetricGroups, "dcgmProfGetSupportedMetricGroups", shared->lib) && ok;
    if (!ok) {
        SetError(s, "DCGM fallback: missing symbols in libdcgm");
        dlclose(shared->lib);
        delete shared;
        return nullptr;
    }

    // Use an in-process embedded host engine. (Do NOT probe for a system
    // nv-hostengine via dcgmConnect: a stale socket left by a previous run
    // yields a handle that initializes fine but fails on watch.)
    (void)f.init();
    if (f.startEmbedded(DCGM_OPERATION_MODE_AUTO, &shared->handle) != DCGM_ST_OK) {
        SetError(s, "DCGM fallback: failed to start embedded host engine "
                    "(needs root or CAP_SYS_ADMIN; driver RmProfilingAdminOnly may be 1)");
        dlclose(shared->lib);
        shared->lib = nullptr;
        delete shared;
        return nullptr;
    }
    shared->embedded = true;

    shared->refCount = 1;
    g_shared = shared;
    if (DebugLogsEnabled()) {
        std::fprintf(stderr, "[utlz:%d] DCGM shared handle acquired (embedded=%d)\n",
                     s->cfg.deviceIndex, shared->embedded ? 1 : 0);
    }
    return shared;
}

void ReleaseDcgmShared(State* s, DcgmShared* shared) {
    (void)s;
    std::lock_guard<std::mutex> lock(g_sharedMutex);
    if (!shared || g_shared != shared) return;
    if (--shared->refCount > 0) return;

    if (shared->embedded) {
        (void)shared->fns.stopEmbedded(shared->handle);
    }
    // Keep the library loaded: other consumers (or dlopen dedup) may still reference it.
    g_shared = nullptr;
    delete shared;
}

// ---- device mapping (CUDA index -> DCGM entity id) via PCI bus id ----

static bool FindDcgmEntityId(const DcgmShared* shared, State* s, int* outEntityId) {
    const DcgmFns& f = shared->fns;

    CUdevice dev = 0;
    if (cuDeviceGet(&dev, s->cfg.deviceIndex) != CUDA_SUCCESS) {
        SetError(s, "DCGM fallback: cuDeviceGet failed");
        return false;
    }
    int domain = 0, bus = 0, devNum = 0;
    if (cuDeviceGetAttribute(&domain, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&bus, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&devNum, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, dev) != CUDA_SUCCESS) {
        SetError(s, "DCGM fallback: reading PCI bus id from CUDA failed");
        return false;
    }
    char want[64];
    // DCGM reports the full slot id, e.g. "0000:03:00.0" (function digit is 0).
    std::snprintf(want, sizeof(want), "%04x:%02x:%02x.0", domain, bus, devNum);

    unsigned int entityIds[DCGM_MAX_NUM_DEVICES];
    int count = 0;
    if (f.getAllDevices(shared->handle, entityIds, &count) != DCGM_ST_OK) {
        SetError(s, "DCGM fallback: dcgmGetAllDevices failed");
        return false;
    }
    for (int i = 0; i < count; ++i) {
        dcgmDeviceAttributes_t attr;
        std::memset(&attr, 0, sizeof(attr));
        attr.version = dcgmDeviceAttributes_version;
        if (f.getDeviceAttributes(shared->handle, entityIds[i], &attr) != DCGM_ST_OK) continue;
        if (std::string(attr.identifiers.pciBusId) == want) {
            *outEntityId = (int)entityIds[i];
            return true;
        }
    }
    // Fallback: assume DCGM/NVML ordering matches CUDA ordering (common in practice).
    if (s->cfg.deviceIndex < count) {
        *outEntityId = s->cfg.deviceIndex;
        if (DebugLogsEnabled()) {
            std::fprintf(stderr, "[utlz:%d] DCGM fallback: PCI match failed; "
                                 "falling back to CUDA index as DCGM entity id\n",
                         s->cfg.deviceIndex);
        }
        return true;
    }
    SetError(s, "DCGM fallback: no matching DCGM entity found");
    return false;
}

// ---- worker ----

void DcgmWorkerLoop(State* s) {
    DcgmBackend* b = (DcgmBackend*)s->dcgmBackend;
    if (!b) return;
    const DcgmShared* shared = b->shared;
    const DcgmFns& f = shared->fns;

    const long long updateFreqUs = 100000; // 100 ms, DCGM's minimum profiling interval
    const int dwellMs = std::max(1, s->cfg.intervalMs) + 200; // let a couple of samples accumulate
    const size_t nMetrics = s->perf.globalMetricNames.size();

    // Carry-forward of the latest known value per metric. DCGM can only watch one
    // profiling group at a time on Volta..Ampere, so a full pass over the groups
    // takes several dwell periods; publishing the merged view after every group
    // keeps every derived metric (e.g. the compute/memory SOL maxima computed on
    // the Go side) populated on every poll instead of only on the polls that happen
    // to drain the record holding that group.
    std::vector<double> latest(nMetrics, std::numeric_limits<double>::quiet_NaN());

    while (!s->stopWorker.load(std::memory_order_relaxed)) {
        bool ok = true;
        for (size_t gi = 0; gi < b->groups.size() && ok && !s->stopWorker.load(std::memory_order_relaxed); ++gi) {
            DcgmGroupPlan& plan = b->groups[gi];
            const dcgmReturn_t wst = f.watchFields(shared->handle, plan.gpuGroup, plan.fieldGroup,
                                                   updateFreqUs, 30.0, 0);
            if (wst != DCGM_ST_OK) {
                SetError(s, "DCGM fallback: dcgmWatchFields failed for metric group " +
                           std::to_string(gi) + " (status " + std::to_string((int)wst) + ")");
                ok = false;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(dwellMs));

            std::vector<dcgmFieldValue_v1> raw(plan.fieldIds.size());
            std::memset(raw.data(), 0, raw.size() * sizeof(dcgmFieldValue_v1));
            if (f.getLatestValuesForFields(shared->handle, b->entityId, plan.fieldIds.data(),
                                           (unsigned int)plan.fieldIds.size(), raw.data()) == DCGM_ST_OK) {
                for (const auto& mf : plan.metricToField) {
                    const dcgmFieldValue_v1& v = raw[mf.second];
                    if (v.status != DCGM_ST_OK) continue;
                    if (DCGM_FP64_IS_BLANK(v.value.dbl)) continue;
                    latest[mf.first] = v.value.dbl * 100.0; // DCGM fraction (0..1) -> percent
                }
            } else {
                SetError(s, "DCGM fallback: dcgmGetLatestValuesForFields failed");
            }
            (void)f.unwatchFields(shared->handle, plan.gpuGroup, plan.fieldGroup);

            // Publish the merged view, but only once at least one metric has a value.
            bool any = false;
            for (double x : latest) {
                if (!std::isnan(x)) { any = true; break; }
            }
            if (any) {
                EmitMetricSnapshot(s, latest, 1, (int)gi, (int)b->groups.size());
            }
        }
        if (!ok) {
            // Back off on a failed cycle (e.g. transient privilege/lock errors) to
            // avoid a tight retry loop, then retry.
            for (int i = 0; i < 10 && !s->stopWorker.load(std::memory_order_relaxed); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
            continue;
        }
    }
    // Unwatch everything on exit.
    for (auto& plan : b->groups) {
        (void)f.unwatchFields(shared->handle, plan.gpuGroup, plan.fieldGroup);
    }
}

// ---- setup ----

bool DcgmSetup(State* s) {
    DcgmShared* shared = AcquireDcgmShared(s);
    if (!shared) return false;

    DcgmBackend* b = new DcgmBackend();
    b->s = s;
    b->shared = shared;

    auto failCleanup = [&]() {
        for (auto& p : b->groups) {
            if (p.fieldGroup) shared->fns.fieldGroupDestroy(shared->handle, p.fieldGroup);
            if (p.gpuGroup) shared->fns.groupDestroy(shared->handle, p.gpuGroup);
        }
        delete b;
        ReleaseDcgmShared(s, shared);
    };

    if (!FindDcgmEntityId(shared, s, &b->entityId)) {
        failCleanup();
        return false;
    }

    // Query supported DCGM metric groups for this GPU.
    dcgmProfGetMetricGroups_t mg;
    std::memset(&mg, 0, sizeof(mg));
    mg.version = dcgmProfGetMetricGroups_version;
    mg.gpuId = (unsigned int)b->entityId;
    const dcgmReturn_t mgSt = shared->fns.profGetSupportedMetricGroups(shared->handle, &mg);
    if (mgSt != DCGM_ST_OK) {
        // On datacenter GPUs this call most often fails for privilege reasons rather
        // than lack of support, so name both possibilities with the raw status.
        SetError(s, "DCGM fallback: dcgmProfGetSupportedMetricGroups failed (status " +
                    std::to_string((int)mgSt) + "). Either this GPU does not support DCGM "
                    "profiling (needs a datacenter GPU, Volta/sm_70 or newer) or privileges "
                    "are missing: run as root, with CAP_SYS_ADMIN (docker --cap-add SYS_ADMIN), "
                    "or set NVreg_RestrictProfilingToAdminUsers=0");
        failCleanup();
        return false;
    }

    // Dedupe the requested metric list.
    std::vector<std::string> requested;
    requested.reserve(s->cfg.requestedMetricNames.size());
    for (const auto& m : s->cfg.requestedMetricNames) {
        if (std::find(requested.begin(), requested.end(), m) == requested.end()) requested.push_back(m);
    }
    s->perf.globalMetricNames = requested;

    // Map each requested metric to a DCGM field, then to the metric group holding it.
    const int nGroups = (int)mg.numMetricGroups;
    std::vector<int> metricGroupIndex(requested.size(), -1);
    for (size_t mi = 0; mi < requested.size(); ++mi) {
        const int fieldId = DcgmFieldIdForMetric(requested[mi]);
        if (fieldId == 0) continue;
        for (int g = 0; g < nGroups; ++g) {
            for (unsigned int fi = 0; fi < mg.metricGroups[g].numFieldIds; ++fi) {
                if (mg.metricGroups[g].fieldIds[fi] == fieldId) {
                    metricGroupIndex[mi] = g;
                    break;
                }
            }
            if (metricGroupIndex[mi] != -1) break;
        }
        if (metricGroupIndex[mi] == -1) {
            // Field exists in the mapping but this GPU does not expose it: degrade to
            // N/A for that metric instead of failing the whole sampler.
            if (DebugLogsEnabled()) {
                std::fprintf(stderr, "[utlz:%d] DCGM fallback: field %d unsupported by this GPU; "
                                     "%s stays N/A\n", s->cfg.deviceIndex, fieldId,
                             requested[mi].c_str());
            }
        }
    }

    // Select the distinct DCGM groups we need (in first-use order).
    std::vector<int> selectedGroups;
    int mappedCount = 0;
    for (size_t mi = 0; mi < requested.size(); ++mi) {
        const int g = metricGroupIndex[mi];
        if (g == -1) continue;
        mappedCount++;
        if (std::find(selectedGroups.begin(), selectedGroups.end(), g) == selectedGroups.end()) {
            selectedGroups.push_back(g);
        }
    }
    if (mappedCount == 0) {
        SetError(s, "DCGM fallback: none of the requested metrics map to DCGM fields");
        failCleanup();
        return false;
    }

    // Create DCGM gpu group + field group per selected metric group.
    for (const int g : selectedGroups) {
        DcgmGroupPlan plan;
        char nameBuf[64];
        std::snprintf(nameBuf, sizeof(nameBuf), "utlz_gpu_%d_g%d", s->cfg.deviceIndex, g);
        if (shared->fns.groupCreate(shared->handle, DCGM_GROUP_EMPTY, nameBuf, &plan.gpuGroup) != DCGM_ST_OK) {
            SetError(s, "DCGM fallback: dcgmGroupCreate failed");
            failCleanup();
            return false;
        }
        if (shared->fns.groupAddEntity(shared->handle, plan.gpuGroup, DCGM_FE_GPU, b->entityId) != DCGM_ST_OK) {
            SetError(s, "DCGM fallback: dcgmGroupAddEntity failed");
            shared->fns.groupDestroy(shared->handle, plan.gpuGroup);
            failCleanup();
            return false;
        }
        for (unsigned int fi = 0; fi < mg.metricGroups[g].numFieldIds; ++fi) {
            plan.fieldIds.push_back(mg.metricGroups[g].fieldIds[fi]);
        }
        std::snprintf(nameBuf, sizeof(nameBuf), "utlz_fields_gpu_%d_g%d", s->cfg.deviceIndex, g);
        if (shared->fns.fieldGroupCreate(shared->handle, (int)plan.fieldIds.size(),
                                         plan.fieldIds.data(), nameBuf, &plan.fieldGroup) != DCGM_ST_OK) {
            SetError(s, "DCGM fallback: dcgmFieldGroupCreate failed");
            shared->fns.groupDestroy(shared->handle, plan.gpuGroup);
            failCleanup();
            return false;
        }
        b->groups.push_back(std::move(plan));
    }

    // Link metric indices to (group, field) positions.
    for (size_t mi = 0; mi < requested.size(); ++mi) {
        const int g = metricGroupIndex[mi];
        if (g == -1) continue;
        const int fieldId = DcgmFieldIdForMetric(requested[mi]);
        size_t gi = 0;
        while (gi < selectedGroups.size() && selectedGroups[gi] != g) ++gi;
        if (gi >= selectedGroups.size()) continue;
        for (size_t fi = 0; fi < b->groups[gi].fieldIds.size(); ++fi) {
            if (b->groups[gi].fieldIds[fi] == fieldId) {
                b->groups[gi].metricToField.emplace_back((int)mi, (int)fi);
                break;
            }
        }
    }

    s->dcgmBackend = b;
    s->dcgmMode = true;
    s->stopWorker.store(false, std::memory_order_relaxed);
    s->worker = std::thread(DcgmWorkerLoop, s);
    s->workerStarted = true;
    if (DebugLogsEnabled()) {
        std::fprintf(stderr, "[utlz:%d] sampler active (DCGM fallback, entity %d, %zu metric groups)\n",
                     s->cfg.deviceIndex, b->entityId, b->groups.size());
    }
    return true;
}

// ---- cleanup ----

void DcgmCleanup(State* s) {
    s->stopWorker.store(true, std::memory_order_relaxed);
    if (s->workerStarted && s->worker.joinable()) {
        s->worker.join();
        s->workerStarted = false;
    }
    if (!s->dcgmBackend) return;

    DcgmBackend* b = (DcgmBackend*)s->dcgmBackend;
    DcgmShared* shared = b->shared;
    const DcgmFns& f = shared->fns;
    for (auto& plan : b->groups) {
        (void)f.unwatchFields(shared->handle, plan.gpuGroup, plan.fieldGroup);
        if (plan.fieldGroup) (void)f.fieldGroupDestroy(shared->handle, plan.fieldGroup);
        if (plan.gpuGroup) (void)f.groupDestroy(shared->handle, plan.gpuGroup);
    }
    delete b;
    s->dcgmBackend = nullptr;
    s->dcgmMode = false;
    ReleaseDcgmShared(s, shared);

    {
        std::lock_guard<std::mutex> lock(s->ringMutex);
        s->ring.clear();
    }
    s->initialized = false;
    if (s->globalInitAcquired) {
        GlobalRelease();
        s->globalInitAcquired = false;
    }
}

} // namespace utlz_sampler_internal
